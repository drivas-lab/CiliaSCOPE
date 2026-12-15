"""Training split and sample-metadata catalog schema.

The per-sample loader-metadata catalog and the train/validation/test
split assignment and manifest that organise a training corpus. The
dataset entry and manifest that reference the sample packages live in
the neutral ``sample_catalog`` module.
"""

from __future__ import annotations


from collections.abc import Mapping
from dataclasses import dataclass, field

from .serde import (
    ContractMixin,
    fingerprint_payload,
)
from .validators import (
    normalize_extra,
    optional_provenance_text,
    require_non_empty_text,
    require_text,
)


@dataclass(frozen=True)
class SampleMetadataEntry:
    """Dataset-level batch metadata keyed by sample_id."""

    sample_id: str
    microscope: str | None = None
    protocol: str | None = None
    cell_line: str | None = None
    extra: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_non_empty_text(self.sample_id, "sample_id")
        object.__setattr__(
            self, "microscope", optional_provenance_text(self.microscope, "microscope")
        )
        object.__setattr__(self, "protocol", optional_provenance_text(self.protocol, "protocol"))
        object.__setattr__(self, "cell_line", optional_provenance_text(self.cell_line, "cell_line"))
        object.__setattr__(self, "extra", dict(normalize_extra(self.extra)))

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"sample_id": self.sample_id}
        if self.microscope is not None:
            payload["microscope"] = self.microscope
        if self.protocol is not None:
            payload["protocol"] = self.protocol
        if self.cell_line is not None:
            payload["cell_line"] = self.cell_line
        if self.extra:
            payload["extra"] = {key: self.extra[key] for key in sorted(self.extra)}
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SampleMetadataEntry:
        return cls(
            sample_id=str(payload["sample_id"]),
            microscope=optional_provenance_text(payload.get("microscope"), "microscope"),
            protocol=optional_provenance_text(payload.get("protocol"), "protocol"),
            cell_line=optional_provenance_text(payload.get("cell_line"), "cell_line"),
            extra=normalize_extra(payload.get("extra")),
        )


@dataclass(frozen=True)
class SampleMetadataCatalog(ContractMixin):
    """Optional dataset-level metadata supplied outside sample packages."""

    entries: list[SampleMetadataEntry]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "entries",
            sorted(list(self.entries), key=lambda entry: entry.sample_id),
        )
        seen: set[str] = set()
        for entry in self.entries:
            if entry.sample_id in seen:
                raise ValueError(
                    f"duplicate sample_id in sample metadata catalog: {entry.sample_id}"
                )
            seen.add(entry.sample_id)

    def to_dict(self) -> dict[str, object]:
        return {"entries": [entry.to_dict() for entry in self.entries]}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SampleMetadataCatalog:
        return cls(
            entries=[SampleMetadataEntry.from_dict(item) for item in list(payload["entries"])]
        )


@dataclass(frozen=True)
class SplitAssignment(ContractMixin):
    """One explicit train/validation split defined on sample ids.

    ``selection_ids`` names the images model selection is allowed to consume,
    the set an in-loop monitored metric is computed over. It is separate from
    ``val_ids`` because a checkpoint chosen by maximising a metric over every
    epoch has consumed the images that metric was measured on, and a fold that
    selected on its own evaluation images reports a maximum over its own test
    statistic rather than a held-out score.
    """

    name: str
    train_ids: list[str]
    val_ids: list[str]
    selection_ids: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_ids", sorted(list(self.train_ids)))
        object.__setattr__(self, "val_ids", sorted(list(self.val_ids)))
        object.__setattr__(self, "selection_ids", sorted(list(self.selection_ids)))
        object.__setattr__(self, "metadata", dict(self.metadata))
        require_non_empty_text(self.name, "name")
        overlap = set(self.train_ids) & set(self.val_ids)
        if overlap:
            raise ValueError(f"split assignment {self.name} has overlapping ids: {sorted(overlap)}")
        # Selection images must be absent from training or the monitored metric
        # is a training metric, which rises with fitting and cannot identify the
        # epoch that generalises. They must be absent from validation or the
        # fold is back to selecting on the images it reports.
        selection = set(self.selection_ids)
        trained_on = selection & set(self.train_ids)
        if trained_on:
            raise ValueError(
                f"split assignment {self.name} selects on trained ids: {sorted(trained_on)}"
            )
        evaluated_on = selection & set(self.val_ids)
        if evaluated_on:
            raise ValueError(
                f"split assignment {self.name} selects on evaluation ids: {sorted(evaluated_on)}"
            )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "train_ids": list(self.train_ids),
            "val_ids": list(self.val_ids),
        }
        if self.selection_ids:
            payload["selection_ids"] = list(self.selection_ids)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SplitAssignment:
        metadata = {
            str(key): str(value) for key, value in dict(payload.get("metadata", {})).items()
        }
        return cls(
            name=str(payload["name"]),
            train_ids=[str(item) for item in list(payload["train_ids"])],
            val_ids=[str(item) for item in list(payload["val_ids"])],
            selection_ids=[str(item) for item in list(payload.get("selection_ids", []))],
            metadata=metadata,
        )


#: The held-out unit of a slide in a split that groups slides differently:
#: the whole slide, or each of its wells.
SLIDE_DISJOINT = "slide_disjoint"
WELL_DISJOINT = "well_disjoint"
_SLIDE_GROUPING_RULES = frozenset({SLIDE_DISJOINT, WELL_DISJOINT})


@dataclass(frozen=True)
class SplitManifest(ContractMixin):
    """Explicit split definitions to be consumed by training jobs.

    ``grouping_by_slide`` is empty for a split that holds out one kind of unit
    throughout, named by ``group_field``. A split that holds out some slides
    whole and others well by well names, for every physical slide, which of
    the two it did, so no reader takes a well-disjoint slide for a
    slide-disjoint one. Such a split groups on ``slide_id``.
    """

    dataset_id: str
    strategy: str
    assignments: list[SplitAssignment]
    group_field: str | None = None
    grouping_by_slide: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "assignments", list(self.assignments))
        require_non_empty_text(self.dataset_id, "dataset_id")
        require_non_empty_text(self.strategy, "strategy")
        names = [assignment.name for assignment in self.assignments]
        if len(names) != len(set(names)):
            raise ValueError("split assignment names must be unique")
        grouping = {
            require_text(slide, "grouping_by_slide slide"): require_text(
                rule, "grouping_by_slide rule"
            )
            for slide, rule in dict(self.grouping_by_slide).items()
        }
        unknown = sorted(set(grouping.values()) - _SLIDE_GROUPING_RULES)
        if unknown:
            raise ValueError(
                f"grouping_by_slide rules must be one of {sorted(_SLIDE_GROUPING_RULES)}, "
                f"got {unknown}"
            )
        if grouping and self.group_field != "slide_id":
            raise ValueError("a per-slide grouping requires group_field 'slide_id'")
        object.__setattr__(self, "grouping_by_slide", dict(sorted(grouping.items())))

    def selected_fingerprint(self, name: str) -> str:
        assignment = self.get_assignment(name)
        payload: dict[str, object] = {
            "dataset_id": self.dataset_id,
            "strategy": self.strategy,
            "group_field": self.group_field,
            "assignment": assignment.to_dict(),
        }
        # Added only when present, so a split that groups one way throughout
        # hashes as if the field did not exist and fingerprints already
        # recorded for such splits stay valid.
        if self.grouping_by_slide:
            payload["grouping_by_slide"] = dict(self.grouping_by_slide)
        return fingerprint_payload(payload)

    def get_assignment(self, name: str) -> SplitAssignment:
        for assignment in self.assignments:
            if assignment.name == name:
                return assignment
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "dataset_id": self.dataset_id,
            "strategy": self.strategy,
            "assignments": [assignment.to_dict() for assignment in self.assignments],
        }
        if self.group_field is not None:
            payload["group_field"] = self.group_field
        if self.grouping_by_slide:
            payload["grouping_by_slide"] = dict(self.grouping_by_slide)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SplitManifest:
        return cls(
            dataset_id=str(payload["dataset_id"]),
            strategy=str(payload["strategy"]),
            group_field=optional_provenance_text(payload.get("group_field"), "group_field"),
            assignments=[SplitAssignment.from_dict(item) for item in list(payload["assignments"])],
            grouping_by_slide=dict(payload.get("grouping_by_slide") or {}),
        )
