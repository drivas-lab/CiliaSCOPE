"""Shared routing for the cilium review queues.

The parent-link and basal-body review surfaces each drive a review-queue
table the same way: a filter button selects the active review filter and
refreshes the surface, a sort change re-renders the table, a clicked row
activates (centres and selects) its cilium, and the "next" action rotates
through the cilia that still need review. This base owns that routing once.
Each surface supplies the parts that genuinely differ: which rows its row
provider yields, which cilium ids are currently live, how a cilium is
activated, and which cilium is currently anchored (the rotation pivot).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from qtpy.QtWidgets import QPushButton


RowT = TypeVar("RowT")


class ReviewQueueControllerBase(ABC, Generic[RowT]):
    """Filter / sort / table-click / next-cilium routing for a review queue.

    ``RowT`` is the surface's typed review-row record, handed unchanged to
    its review-queue table.
    """

    def __init__(
        self,
        *,
        review_queue_adapter_getter: Callable[[], Any | None],
        review_filter_getter: Callable[[], str],
        review_filter_setter: Callable[[str], None],
        refresh_status: Callable[[], None],
    ) -> None:
        self._review_queue_adapter_getter = review_queue_adapter_getter
        self._review_filter_getter = review_filter_getter
        self._review_filter_setter = review_filter_setter
        self._refresh_status = refresh_status

    # Surface-specific data sources ------------------------------------

    @abstractmethod
    def filtered_review_rows(self) -> list[RowT]:
        """Rows for the current filter, already display-resolved and sorted."""

    @abstractmethod
    def _live_cilium_ids(self) -> list[int]:
        """Cilium ids that currently exist, used to validate a clicked row."""

    @abstractmethod
    def _activate_cilium(self, cilium_id: int) -> None:
        """Centre the viewer on the cilium and select it for review."""

    @abstractmethod
    def _current_review_cilium_id(self) -> int | None:
        """The cilium the rotation advances from (pending or selected)."""

    # Shared routing ---------------------------------------------------

    def on_review_filter_clicked(
        self,
        button: QPushButton,
        *,
        valid_filters: tuple[str, ...],
    ) -> None:
        filter_id = button.property("filter_id")
        if filter_id not in valid_filters:
            return
        self._review_filter_setter(str(filter_id))
        self._refresh_status()

    def on_review_sort_changed(self, _index: int) -> None:
        self.refresh_review_table()

    def refresh_review_table(self) -> None:
        adapter = self._review_queue_adapter_getter()
        if adapter is None:
            return
        adapter.refresh_rows(
            review_filter=self._review_filter_getter(),
            rows=self.filtered_review_rows(),
        )

    def on_review_table_cell_clicked(self, row: int, _column: int) -> None:
        adapter = self._review_queue_adapter_getter()
        if adapter is None:
            return
        adapter.activate_clicked_row(
            row,
            live_cilium_ids=self._live_cilium_ids(),
            activate_cilium=self._activate_cilium,
        )

    def next_review_cilium_id(self, needs_review: list[int]) -> int:
        current = self._current_review_cilium_id()
        if current not in needs_review:
            return needs_review[0]
        current_index = needs_review.index(int(current))
        return needs_review[(current_index + 1) % len(needs_review)]
