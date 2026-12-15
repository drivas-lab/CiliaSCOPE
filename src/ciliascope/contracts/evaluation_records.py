"""Held-out evaluation records for model promotion evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .serde import ContractMixin
from ciliascope.io.yaml_files import read_yaml
from .validators import (
    require_finite,
    require_git_sha,
    require_real_number,
    require_sha256,
    require_string_keyed_mapping,
    require_text,
)
from .provenance import is_placeholder_provenance_text


def _require_text_tuple(raw: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        raise TypeError(f"{field_name} must be a list or tuple")
    values = tuple(require_text(value, f"{field_name}[]") for value in raw)
    if not values:
        raise ValueError(f"{field_name} must be non-empty")
    return values


def _reject_placeholder_text(value: object, path: str) -> None:
    if isinstance(value, str):
        if is_placeholder_provenance_text(value):
            raise ValueError(f"{path} contains placeholder text: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            require_text(key, f"{path} key")
            _reject_placeholder_text(key, f"{path}.{key}")
            _reject_placeholder_text(item, f"{path}.{key}")
        return
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _reject_placeholder_text(item, f"{path}[{index}]")


def _require_metric_definitions(raw: object) -> Mapping[str, object]:
    definitions = require_string_keyed_mapping(
        raw, "metric_definitions", non_empty=True
    )
    for metric_name, definition in definitions.items():
        require_string_keyed_mapping(
            definition, f"metric_definitions.{metric_name}", non_empty=True
        )
    return definitions


def _metric_higher_is_better(
    metric_definitions: Mapping[str, object],
    metric_name: str,
) -> bool:
    definition = metric_definitions[metric_name]
    if not isinstance(definition, Mapping):
        raise TypeError(f"metric_definitions.{metric_name} must be a mapping")
    direction = definition.get("higher_is_better")
    if not isinstance(direction, bool):
        raise ValueError(
            f"metric_definitions.{metric_name}.higher_is_better must be true or false"
        )
    return direction


def _require_numeric_metric_mapping(
    raw: object,
    field_name: str,
    metric_names: set[str],
) -> dict[str, float | int]:
    mapping = require_string_keyed_mapping(raw, field_name, non_empty=True)
    values: dict[str, float | int] = {}
    for metric_name, value in mapping.items():
        name = require_text(metric_name, f"{field_name} key")
        if name not in metric_names:
            raise ValueError(
                f"{field_name}.{name} must be declared in metric_definitions"
            )
        require_real_number(value, f"{field_name}.{name}")
        require_finite(value, f"{field_name}.{name}")
        values[name] = value
    return values


def _require_fold_results(
    raw: object,
    *,
    metric_names: set[str],
) -> tuple[Mapping[str, object], ...]:
    if not isinstance(raw, list | tuple):
        raise TypeError("per_fold_results must be a list or tuple")
    if not raw:
        raise ValueError("per_fold_results must be non-empty")
    folds: list[Mapping[str, object]] = []
    for index, fold in enumerate(raw):
        if not isinstance(fold, Mapping):
            raise TypeError(f"per_fold_results[{index}] must be a mapping")
        fold_id = require_text(
            fold.get("fold_id"),
            f"per_fold_results[{index}].fold_id",
        )
        held_out_groups = _require_text_tuple(
            fold.get("held_out_groups"),
            f"per_fold_results[{index}].held_out_groups",
        )
        metrics = require_string_keyed_mapping(
            fold.get("metrics"),
            f"per_fold_results[{index}].metrics",
            non_empty=True,
        )
        metrics = _require_numeric_metric_mapping(
            metrics,
            f"per_fold_results[{index}].metrics",
            metric_names,
        )
        folds.append(
            {
                "fold_id": fold_id,
                "held_out_groups": list(held_out_groups),
                "metrics": metrics,
            }
        )
    return tuple(folds)


def _require_fold_metrics_meet_thresholds(
    *,
    folds: tuple[Mapping[str, object], ...],
    metric_definitions: Mapping[str, object],
    acceptance_thresholds: Mapping[str, object],
) -> None:
    for metric_name, threshold in acceptance_thresholds.items():
        higher_is_better = _metric_higher_is_better(
            metric_definitions,
            metric_name,
        )
        for index, fold in enumerate(folds):
            metrics = fold["metrics"]
            if not isinstance(metrics, Mapping):
                raise TypeError(f"per_fold_results[{index}].metrics must be a mapping")
            if metric_name not in metrics:
                raise ValueError(
                    f"per_fold_results[{index}].metrics.{metric_name} "
                    "is required by acceptance_thresholds"
                )
            value = metrics[metric_name]
            if not isinstance(value, int | float):
                raise TypeError(
                    f"per_fold_results[{index}].metrics.{metric_name} "
                    "must be numeric"
                )
            if higher_is_better and value < threshold:
                raise ValueError(
                    f"per_fold_results[{index}].metrics.{metric_name} "
                    f"{value!r} is below acceptance_thresholds.{metric_name} "
                    f"{threshold!r}"
                )
            if not higher_is_better and value > threshold:
                raise ValueError(
                    f"per_fold_results[{index}].metrics.{metric_name} "
                    f"{value!r} is above acceptance_thresholds.{metric_name} "
                    f"{threshold!r}"
                )


@dataclass(frozen=True)
class EvaluationRecord(ContractMixin):
    """Validated evidence that a model was evaluated on held-out groups."""

    split_strategy: str
    grouping_field: str
    held_out_groups: tuple[str, ...]
    dataset_fingerprint: str
    metric_definitions: Mapping[str, object]
    cohort_ids: tuple[str, ...]
    per_fold_results: tuple[Mapping[str, object], ...]
    acceptance_thresholds: Mapping[str, object]
    training_commit_sha: str | None = None
    artifact_fingerprint: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "split_strategy",
            require_text(self.split_strategy, "split_strategy"),
        )
        object.__setattr__(
            self,
            "grouping_field",
            require_text(self.grouping_field, "grouping_field"),
        )
        object.__setattr__(
            self,
            "held_out_groups",
            _require_text_tuple(self.held_out_groups, "held_out_groups"),
        )
        object.__setattr__(
            self,
            "dataset_fingerprint",
            require_text(self.dataset_fingerprint, "dataset_fingerprint"),
        )
        require_sha256(self.dataset_fingerprint, "dataset_fingerprint")
        object.__setattr__(
            self,
            "metric_definitions",
            _require_metric_definitions(self.metric_definitions),
        )
        metric_names = set(self.metric_definitions)
        object.__setattr__(
            self,
            "cohort_ids",
            _require_text_tuple(self.cohort_ids, "cohort_ids"),
        )
        object.__setattr__(
            self,
            "per_fold_results",
            _require_fold_results(self.per_fold_results, metric_names=metric_names),
        )
        fold_groups = {
            group
            for fold in self.per_fold_results
            for group in fold["held_out_groups"]
        }
        if fold_groups != set(self.held_out_groups):
            raise ValueError(
                "held_out_groups must equal the union of per-fold held_out_groups"
            )
        object.__setattr__(
            self,
            "acceptance_thresholds",
            _require_numeric_metric_mapping(
                self.acceptance_thresholds,
                "acceptance_thresholds",
                metric_names,
            ),
        )
        _require_fold_metrics_meet_thresholds(
            folds=self.per_fold_results,
            metric_definitions=self.metric_definitions,
            acceptance_thresholds=self.acceptance_thresholds,
        )
        if self.training_commit_sha is not None:
            object.__setattr__(
                self,
                "training_commit_sha",
                require_git_sha(self.training_commit_sha, "training_commit_sha"),
            )
        if self.artifact_fingerprint is not None:
            object.__setattr__(
                self,
                "artifact_fingerprint",
                require_text(self.artifact_fingerprint, "artifact_fingerprint"),
            )
            require_sha256(self.artifact_fingerprint, "artifact_fingerprint")
        if self.training_commit_sha is None and self.artifact_fingerprint is None:
            raise ValueError(
                "evaluation records require training_commit_sha or artifact_fingerprint"
            )
        _reject_placeholder_text(self.to_dict(), "evaluation record")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "split_strategy": self.split_strategy,
            "grouping_field": self.grouping_field,
            "held_out_groups": list(self.held_out_groups),
            "dataset_fingerprint": self.dataset_fingerprint,
            "metric_definitions": dict(self.metric_definitions),
            "cohort_ids": list(self.cohort_ids),
            "per_fold_results": [dict(fold) for fold in self.per_fold_results],
            "acceptance_thresholds": dict(self.acceptance_thresholds),
        }
        if self.training_commit_sha is not None:
            payload["training_commit_sha"] = self.training_commit_sha
        if self.artifact_fingerprint is not None:
            payload["artifact_fingerprint"] = self.artifact_fingerprint
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> EvaluationRecord:
        if not isinstance(payload, Mapping):
            raise TypeError("evaluation record payload must be a mapping")
        return cls(
            split_strategy=payload.get("split_strategy"),
            grouping_field=payload.get("grouping_field"),
            held_out_groups=payload.get("held_out_groups"),
            dataset_fingerprint=payload.get("dataset_fingerprint"),
            metric_definitions=payload.get("metric_definitions"),
            cohort_ids=payload.get("cohort_ids"),
            per_fold_results=payload.get("per_fold_results"),
            acceptance_thresholds=payload.get("acceptance_thresholds"),
            training_commit_sha=payload.get("training_commit_sha"),
            artifact_fingerprint=payload.get("artifact_fingerprint"),
        )


def load_evaluation_record(path: Path) -> EvaluationRecord:
    return EvaluationRecord.from_dict(read_yaml(path))


def validate_evaluation_record_file(path: Path) -> EvaluationRecord:
    return load_evaluation_record(path)


def evaluation_record_from_grouped_folds(
    *,
    split_strategy: str,
    grouping_field: str,
    group_ids: list[str] | tuple[str, ...],
    folds: list[tuple[list[int], list[int]]] | tuple[
        tuple[list[int], list[int]],
        ...,
    ],
    fold_metrics: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
    dataset_fingerprint: str,
    metric_definitions: Mapping[str, object],
    cohort_ids: list[str] | tuple[str, ...],
    acceptance_thresholds: Mapping[str, object],
    training_commit_sha: str | None = None,
    artifact_fingerprint: str | None = None,
) -> EvaluationRecord:
    """Build promotion evidence from grouped split indices and fold metrics."""

    groups = _require_text_tuple(group_ids, "group_ids")
    if not isinstance(folds, list | tuple):
        raise TypeError("folds must be a list or tuple")
    if not isinstance(fold_metrics, list | tuple):
        raise TypeError("fold_metrics must be a list or tuple")
    if len(folds) != len(fold_metrics):
        raise ValueError("fold_metrics length must match folds length")

    per_fold_results: list[Mapping[str, object]] = []
    held_out_groups: set[str] = set()
    for index, fold in enumerate(folds):
        if not isinstance(fold, tuple | list) or len(fold) != 2:
            raise TypeError(f"folds[{index}] must contain train and validation indices")
        train_idx, val_idx = fold
        if not isinstance(train_idx, list | tuple):
            raise TypeError(f"folds[{index}] train indices must be a list or tuple")
        if not isinstance(val_idx, list | tuple):
            raise TypeError(f"folds[{index}] validation indices must be a list or tuple")
        train_groups = {
            groups[_require_index(i, len(groups), index)] for i in train_idx
        }
        fold_groups = sorted(
            {groups[_require_index(i, len(groups), index)] for i in val_idx}
        )
        if not fold_groups:
            raise ValueError(f"folds[{index}] must hold out at least one group")
        overlap = train_groups & set(fold_groups)
        if overlap:
            joined = ", ".join(sorted(overlap))
            raise ValueError(
                f"folds[{index}] trains on held-out group(s): {joined}"
            )
        held_out_groups.update(fold_groups)
        per_fold_results.append(
            {
                "fold_id": f"fold-{index}",
                "held_out_groups": fold_groups,
                "metrics": dict(fold_metrics[index]),
            }
        )

    return EvaluationRecord(
        split_strategy=split_strategy,
        grouping_field=grouping_field,
        held_out_groups=tuple(sorted(held_out_groups)),
        dataset_fingerprint=dataset_fingerprint,
        metric_definitions=metric_definitions,
        cohort_ids=cohort_ids,
        per_fold_results=tuple(per_fold_results),
        acceptance_thresholds=acceptance_thresholds,
        training_commit_sha=training_commit_sha,
        artifact_fingerprint=artifact_fingerprint,
    )


def _require_index(raw: object, group_count: int, fold_index: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"folds[{fold_index}] validation indices must be integers")
    if raw < 0 or raw >= group_count:
        raise ValueError(
            f"folds[{fold_index}] validation index {raw} is outside group_ids"
        )
    return raw
