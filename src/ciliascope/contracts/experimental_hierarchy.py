"""Explicit experimental hierarchy and randomization contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, Protocol, cast

from .validators import require_exact_keys
from .provenance import is_placeholder_provenance_text

HierarchyLevelId = Literal[
    "fov",
    "well",
    "biological_replicate",
    "animal",
    "organoid",
    "patient_line",
    "differentiation_batch",
    "technical_replicate",
]

HierarchyRowField = Literal[
    "sample_id",
    "well_id",
    "biological_replicate_id",
    "animal_id",
    "organoid_id",
    "patient_line_id",
    "differentiation_batch_id",
    "technical_replicate_id",
]

LEVEL_ROW_FIELDS: dict[HierarchyLevelId, HierarchyRowField] = {
    "fov": "sample_id",
    "well": "well_id",
    "biological_replicate": "biological_replicate_id",
    "animal": "animal_id",
    "organoid": "organoid_id",
    "patient_line": "patient_line_id",
    "differentiation_batch": "differentiation_batch_id",
    "technical_replicate": "technical_replicate_id",
}


@dataclass(frozen=True)
class ExperimentalHierarchyLevel:
    """One allowlisted cohort-row identity in a fine-to-coarse hierarchy."""

    level_id: HierarchyLevelId
    row_field: HierarchyRowField

    def __post_init__(self) -> None:
        expected = LEVEL_ROW_FIELDS.get(self.level_id)
        if expected is None:
            raise ValueError(f"unknown hierarchy level_id {self.level_id!r}")
        if self.row_field != expected:
            raise ValueError(
                f"level_id {self.level_id!r} requires row_field {expected!r}, "
                f"got {self.row_field!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {"level_id": self.level_id, "row_field": self.row_field}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ExperimentalHierarchyLevel:
        require_exact_keys(
            payload,
            frozenset({"level_id", "row_field"}),
            "experimental hierarchy level",
        )
        return cls(
            level_id=cast(HierarchyLevelId, payload["level_id"]),
            row_field=cast(HierarchyRowField, payload["row_field"]),
        )


@dataclass(frozen=True)
class ExperimentalHierarchy:
    """Ordered cohort hierarchy whose levels run from fine to coarse."""

    levels: tuple[ExperimentalHierarchyLevel, ...]

    def __post_init__(self) -> None:
        levels = tuple(self.levels)
        if not levels:
            raise ValueError("experimental hierarchy levels must be non-empty")
        for index, level in enumerate(levels):
            if not isinstance(level, ExperimentalHierarchyLevel):
                raise TypeError(
                    f"levels[{index}] must be an ExperimentalHierarchyLevel, "
                    f"got {type(level).__name__}"
                )
        first = levels[0]
        if first.level_id != "fov" or first.row_field != "sample_id":
            raise ValueError("the first hierarchy level must be the current fov/sample_id node")
        level_ids = [level.level_id for level in levels]
        duplicate_level_ids = sorted(
            level_id for level_id in set(level_ids) if level_ids.count(level_id) > 1
        )
        if duplicate_level_ids:
            raise ValueError(
                f"experimental hierarchy has duplicate level_id values: {duplicate_level_ids}"
            )
        row_fields = [level.row_field for level in levels]
        duplicate_row_fields = sorted(
            row_field for row_field in set(row_fields) if row_fields.count(row_field) > 1
        )
        if duplicate_row_fields:
            raise ValueError(
                f"experimental hierarchy has duplicate row_field values: {duplicate_row_fields}"
            )
        object.__setattr__(self, "levels", levels)

    def to_dict(self) -> dict[str, object]:
        return {"levels": [level.to_dict() for level in self.levels]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ExperimentalHierarchy:
        require_exact_keys(
            payload,
            frozenset({"levels"}),
            "experimental hierarchy",
        )
        raw_levels = payload["levels"]
        if not isinstance(raw_levels, list):
            raise TypeError("experimental hierarchy levels must be a list")
        levels: list[ExperimentalHierarchyLevel] = []
        for index, raw_level in enumerate(raw_levels):
            if not isinstance(raw_level, Mapping):
                raise TypeError(f"experimental hierarchy levels[{index}] must be a mapping")
            levels.append(ExperimentalHierarchyLevel.from_dict(raw_level))
        return cls(levels=tuple(levels))


@dataclass(frozen=True)
class RandomizationSpecification:
    """The declared hierarchy level independently assigned to conditions."""

    level_id: HierarchyLevelId

    def __post_init__(self) -> None:
        if self.level_id not in LEVEL_ROW_FIELDS:
            raise ValueError(f"unknown randomization level_id {self.level_id!r}")

    def to_dict(self) -> dict[str, object]:
        return {"level_id": self.level_id}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> RandomizationSpecification:
        require_exact_keys(
            payload,
            frozenset({"level_id"}),
            "randomization specification",
        )
        return cls(level_id=cast(HierarchyLevelId, payload["level_id"]))


def validate_randomization(
    hierarchy: ExperimentalHierarchy,
    randomization: RandomizationSpecification,
) -> None:
    """Require the randomized unit to be one declared hierarchy level."""

    declared = {level.level_id for level in hierarchy.levels}
    if randomization.level_id not in declared:
        raise ValueError(
            f"randomization level {randomization.level_id!r} must reference the declared hierarchy"
        )


class HierarchySample(Protocol):
    """Cohort-row fields needed to validate an experimental structure."""

    sample_id: str
    condition: str
    well_id: str | None
    biological_replicate_id: str | None
    animal_id: str | None
    organoid_id: str | None
    patient_line_id: str | None
    differentiation_batch_id: str | None
    technical_replicate_id: int | None


def validate_experimental_structure(
    *,
    hierarchy: ExperimentalHierarchy,
    randomization: RandomizationSpecification,
    samples: Sequence[HierarchySample],
    allow_cross_condition_randomized_identities: bool = False,
) -> None:
    """Validate declared identities, nesting, and randomized-unit conditions."""

    if not isinstance(allow_cross_condition_randomized_identities, bool):
        raise TypeError("allow_cross_condition_randomized_identities must be a bool")
    validate_randomization(hierarchy, randomization)
    if not samples:
        raise ValueError("experimental structure samples must be non-empty")
    for level in hierarchy.levels:
        _validate_every_declared_identity(level, samples)
    for child, parent in pairwise(hierarchy.levels):
        _require_one_parent_per_child(child, parent, samples)
    if not allow_cross_condition_randomized_identities:
        _require_one_condition_per_randomized_identity(randomization, samples)


def _validate_every_declared_identity(
    level: ExperimentalHierarchyLevel,
    samples: Sequence[HierarchySample],
) -> None:
    for index, sample in enumerate(samples):
        _normalized_identity(
            sample,
            level,
            context=f"samples[{index}]",
        )


def _require_one_parent_per_child(
    child: ExperimentalHierarchyLevel,
    parent: ExperimentalHierarchyLevel,
    samples: Sequence[HierarchySample],
) -> None:
    parents_by_child: dict[str | int, set[str | int]] = {}
    for index, sample in enumerate(samples):
        child_id = _normalized_identity(sample, child, context=f"samples[{index}]")
        parent_id = _normalized_identity(sample, parent, context=f"samples[{index}]")
        parents_by_child.setdefault(child_id, set()).add(parent_id)
    for child_id, parent_ids in parents_by_child.items():
        if len(parent_ids) > 1:
            raise ValueError(
                f"{child.row_field} identity {child_id!r} maps to more than one "
                f"{parent.row_field} parent: {sorted(parent_ids, key=str)!r}"
            )


def _require_one_condition_per_randomized_identity(
    randomization: RandomizationSpecification,
    samples: Sequence[HierarchySample],
) -> None:
    level = ExperimentalHierarchyLevel(
        randomization.level_id,
        LEVEL_ROW_FIELDS[randomization.level_id],
    )
    conditions_by_identity: dict[str | int, set[str]] = {}
    for index, sample in enumerate(samples):
        identity = _normalized_identity(sample, level, context=f"samples[{index}]")
        condition = getattr(sample, "condition", None)
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError(f"samples[{index}].condition must be populated text")
        conditions_by_identity.setdefault(identity, set()).add(condition)
    for identity, conditions in conditions_by_identity.items():
        if len(conditions) > 1:
            raise ValueError(
                f"randomized {level.row_field} identity {identity!r} maps to more "
                f"than one condition: {sorted(conditions)!r}"
            )


def _normalized_identity(
    sample: HierarchySample,
    level: ExperimentalHierarchyLevel,
    *,
    context: str,
) -> str | int:
    value = getattr(sample, level.row_field, None)
    field_name = level.row_field
    if field_name == "technical_replicate_id":
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{context}.{field_name} must be a populated positive integer")
        return value
    if not isinstance(value, str) or not value.strip() or is_placeholder_provenance_text(value):
        raise ValueError(f"{context}.{field_name} must be populated non-placeholder text")
    return value
