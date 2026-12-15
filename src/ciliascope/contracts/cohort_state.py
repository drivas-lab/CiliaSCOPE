"""Pure state of the Corpus tab's sample table: rows, filters, grouping and selection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from ciliascope.contracts.sample_package import (
    SampleAnnotationStatus,
    SamplePackage,
)

# The Corpus table's columns, left to right. The columns the tab filters on
# (annotator, condition, state) follow the sample name, so a narrow dock
# shows the values a filter acts on without scrolling sideways.
COHORT_SAMPLE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "annotator",
    "condition",
    "state_pills",
    "slide_id",
    "replicate",
    "position",
    "microscope",
    "objective",
    "last_modified",
)

CohortGroupBy = Literal["none", "condition", "microscope", "annotator", "state"]
CohortStateFilter = Literal[
    "all",
    "unmasked",
    "mask only",
    "linked",
    "complete",
    "exported",
]

GROUP_BY_VALUES: tuple[CohortGroupBy, ...] = (
    "none",
    "condition",
    "microscope",
    "annotator",
    "state",
)
STATE_FILTER_VALUES: tuple[CohortStateFilter, ...] = (
    "all",
    "unmasked",
    "mask only",
    "linked",
    "complete",
    "exported",
)

_KEEP = object()


@dataclass(frozen=True)
class _AnnotatorNotRecorded:
    """The annotator filter value that selects packages recording no annotator.

    A package's annotator is optional, so "packages nobody is named on" is a
    choice of its own. It is a distinct value rather than a reserved string,
    so that no annotator's real name can collide with it.
    """

    def __repr__(self) -> str:
        return "ANNOTATOR_NOT_RECORDED"


ANNOTATOR_NOT_RECORDED = _AnnotatorNotRecorded()

AnnotatorFilter = str | _AnnotatorNotRecorded | None


@dataclass(frozen=True)
class CohortSampleRow:
    """One row of the Corpus tab's sample table.

    A row is identified by ``image_key``, the key of its package's image
    (:mod:`ciliascope.io.package.image_key`): two rows may share a sample id
    and hold different images. ``sample_id`` is the label the table shows.
    """

    sample_id: str
    image_key: str
    package_dir: Path
    slide_id: str | None
    condition: str | None = None
    replicate: str | None = None
    position: str | None = None
    microscope: str | None = None
    objective: str | None = None
    annotator: str | None = None
    state_pills: tuple[str, ...] = ("exported",)
    last_modified: str | None = None


@dataclass(frozen=True)
class CohortTableState:
    """Filter, grouping, and selection state for the cohort sample table."""

    rows: tuple[CohortSampleRow, ...] = ()
    group_by: CohortGroupBy = "none"
    free_text: str = ""
    condition_filter: str | None = None
    # ``None`` shows every annotator; a name shows the rows of that annotator;
    # ``ANNOTATOR_NOT_RECORDED`` shows the rows whose package names nobody.
    annotator_filter: AnnotatorFilter = None
    state_filter: CohortStateFilter = "all"
    # The selected rows, by image key.
    selected_image_keys: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.group_by not in GROUP_BY_VALUES:
            raise ValueError(f"group_by must be one of {GROUP_BY_VALUES}")
        if self.state_filter not in STATE_FILTER_VALUES:
            raise ValueError(f"state_filter must be one of {STATE_FILTER_VALUES}")
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(
            self,
            "selected_image_keys",
            frozenset(str(image_key) for image_key in self.selected_image_keys),
        )

    def with_rows(self, rows: Iterable[CohortSampleRow]) -> CohortTableState:
        rows_tuple = tuple(rows)
        visible_keys = {row.image_key for row in rows_tuple}
        return replace(
            self,
            rows=rows_tuple,
            selected_image_keys=frozenset(
                image_key
                for image_key in self.selected_image_keys
                if image_key in visible_keys
            ),
        )

    def with_filter(
        self,
        *,
        free_text: str | None = None,
        condition_filter: str | None | object = _KEEP,
        annotator_filter: AnnotatorFilter | object = _KEEP,
        state_filter: CohortStateFilter | None = None,
    ) -> CohortTableState:
        return replace(
            self,
            free_text=self.free_text if free_text is None else free_text,
            condition_filter=(
                self.condition_filter
                if condition_filter is _KEEP
                else condition_filter  # type: ignore[arg-type]
            ),
            annotator_filter=(
                self.annotator_filter
                if annotator_filter is _KEEP
                else annotator_filter  # type: ignore[arg-type]
            ),
            state_filter=self.state_filter if state_filter is None else state_filter,
        )

    def with_group_by(self, group_by: CohortGroupBy) -> CohortTableState:
        return replace(self, group_by=group_by)

    def toggle_selected(
        self,
        image_key: str,
        *,
        selected: bool | None = None,
    ) -> CohortTableState:
        current = set(self.selected_image_keys)
        if selected is None:
            selected = image_key not in current
        if selected:
            current.add(image_key)
        else:
            current.discard(image_key)
        return replace(self, selected_image_keys=frozenset(current))

    def clear_selection(self) -> CohortTableState:
        return replace(self, selected_image_keys=frozenset())

    def filtered_rows(self) -> tuple[CohortSampleRow, ...]:
        query = self.free_text.strip().casefold()
        rows = self.rows
        if query:
            rows = tuple(row for row in rows if query in row.sample_id.casefold())
        if self.condition_filter:
            rows = tuple(
                row
                for row in rows
                if (row.condition or "").casefold()
                == self.condition_filter.casefold()
            )
        if self.annotator_filter == ANNOTATOR_NOT_RECORDED:
            rows = tuple(row for row in rows if not (row.annotator or "").strip())
        elif isinstance(self.annotator_filter, str) and self.annotator_filter:
            rows = tuple(
                row
                for row in rows
                if (row.annotator or "").casefold()
                == self.annotator_filter.casefold()
            )
        if self.state_filter != "all":
            rows = tuple(
                row for row in rows if self.state_filter in set(row.state_pills)
            )
        return tuple(sorted(rows, key=lambda row: (row.sample_id.casefold(), row.image_key)))

    def grouped_rows(self) -> tuple[tuple[str, tuple[CohortSampleRow, ...]], ...]:
        if self.group_by == "none":
            return (("all", self.filtered_rows()),)
        buckets: dict[str, list[CohortSampleRow]] = {}
        for row in self.filtered_rows():
            group = _group_value(row, self.group_by)
            buckets.setdefault(group, []).append(row)
        if self.group_by == "state":
            # States read in the order a package moves through them, not
            # alphabetically, so the groups follow the annotation workflow.
            def order(value: str) -> tuple[bool, int, str]:
                position = (
                    STATE_FILTER_VALUES.index(value)
                    if value in STATE_FILTER_VALUES
                    else len(STATE_FILTER_VALUES)
                )
                return (value == "unassigned", position, value)
        else:
            def order(value: str) -> tuple[bool, int, str]:
                return (value == "unassigned", 0, value)
        return tuple(
            (group, tuple(buckets[group])) for group in sorted(buckets, key=order)
        )

    def visible_selected_rows(self) -> tuple[CohortSampleRow, ...]:
        selected = self.selected_image_keys
        return tuple(row for row in self.filtered_rows() if row.image_key in selected)


def row_from_sample_package(
    package: SamplePackage,
    *,
    package_dir: str | Path,
    image_key: str,
    last_modified: str | None = None,
) -> CohortSampleRow:
    """Convert a SamplePackage contract, and the key of its image, into one table row."""

    return CohortSampleRow(
        sample_id=package.sample_id,
        image_key=image_key,
        package_dir=Path(package_dir),
        slide_id=package.slide_id,
        condition=package.condition,
        replicate=package.replicate,
        position=package.position,
        microscope=package.microscope,
        objective=package.objective,
        annotator=package.annotator,
        state_pills=_state_pills(package.annotation_status),
        last_modified=last_modified,
    )


def _state_pills(status: SampleAnnotationStatus | None) -> tuple[str, ...]:
    if status is None:
        return ("exported",)
    pills: list[str] = []
    if status.cilium_mask == "incomplete" and status.nucleus_mask == "incomplete":
        pills.append("unmasked")
    elif status.parent_nucleus_links != "complete":
        pills.append("mask only")
    if status.parent_nucleus_links == "complete":
        pills.append("linked")
    if (
        status.cilium_mask == "complete"
        and status.nucleus_mask == "complete"
        and status.parent_nucleus_links == "complete"
        and status.basal_bodies in {"complete", "not_applicable"}
    ):
        pills.append("complete")
    pills.append("exported")
    return tuple(dict.fromkeys(pills))


def _group_value(row: CohortSampleRow, group_by: CohortGroupBy) -> str:
    if group_by == "state":
        for state_name in ("complete", "linked", "mask only", "unmasked", "exported"):
            if state_name in row.state_pills:
                return state_name
        return "unassigned"
    value = getattr(row, group_by)
    if value is None or not str(value).strip():
        return "unassigned"
    return str(value)
