"""Group-aware split utilities for biological datasets.

A split names each sample the way its dataset manifest names it
(:meth:`~ciliascope.contracts.sample_catalog.DatasetManifest.sample_name`):
by image key for a manifest built from received or registered packages,
where two images may share a sample id, and by sample id for the frozen lab
corpus.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ciliascope.contracts.provenance import source_lab_group
from ciliascope.contracts.sample_catalog import DatasetManifest
from ciliascope.contracts.training_datasets import (
    SplitAssignment,
    SplitManifest,
)


def grouped_kfold(
    group_ids: list[str],
    n_splits: int,
    seed: int,
    stratify_labels: list[int] | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Return sorted train and validation indices for group-disjoint folds. Only
    stratified splitting shuffles and uses the seed. Unstratified splits use
    GroupKFold.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if len(group_ids) < n_splits:
        raise ValueError(
            f"need at least {n_splits} samples, got {len(group_ids)}"
        )
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    groups = np.asarray(group_ids)
    sample_indices = np.arange(len(group_ids))
    if stratify_labels is None:
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(sample_indices, groups=groups)
    else:
        if len(stratify_labels) != len(group_ids):
            raise ValueError("stratify_labels length must match group_ids length")
        labels = np.asarray(stratify_labels)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(sample_indices, y=labels, groups=groups)

    folds: list[tuple[list[int], list[int]]] = []
    for train_idx, val_idx in split_iter:
        folds.append((sorted(train_idx.tolist()), sorted(val_idx.tolist())))
    return folds


def write_default_split_manifest(
    dataset_manifest: DatasetManifest,
    path: str | Path,
    *,
    validation_count: int = 1,
) -> SplitManifest:
    """Write a single-assignment split YAML reserving the last ``validation_count``
    samples for validation.

    Uses ``default_holdout`` (``intended_use="smoke_test_only"``), or
    ``default_train_only`` (``intended_use="train_only_export"``) when
    ``validation_count == 0``. Raises ``ValueError`` if negative or leaving no
    training sample.
    """

    sample_ids = list(dataset_manifest.sample_names())
    if validation_count < 0 or validation_count >= len(sample_ids):
        raise ValueError(
            "validation_count must be non-negative and leave at least one "
            "training sample"
        )

    if validation_count == 0:
        train_ids = sample_ids
        val_ids: list[str] = []
        strategy = "default_train_only"
        metadata = {"intended_use": "train_only_export"}
    else:
        train_ids = sample_ids[:-validation_count]
        val_ids = sample_ids[-validation_count:]
        strategy = "default_holdout"
        metadata = {"intended_use": "smoke_test_only"}
    manifest = SplitManifest(
        dataset_id=dataset_manifest.dataset_id,
        strategy=strategy,
        assignments=[
            SplitAssignment(
                name="default",
                train_ids=train_ids,
                val_ids=val_ids,
                metadata=metadata,
            )
        ],
    )
    manifest.write_yaml(path)
    return manifest


def write_group_split_manifest(
    dataset_manifest: DatasetManifest,
    path: str | Path,
    *,
    group_field: str,
) -> SplitManifest:
    """Write a ``leave_one_group_out`` split YAML ordered by ``group_field`` value with
    sorted train and validation names.

    Falls back to ``entry.extra`` and normalizes ``source_lab`` via
    ``source_lab_group``. Raises ``ValueError`` if any entry lacks the field, fewer
    than two values exist, or any fold has no training sample.
    """

    groups: dict[str, list[str]] = {}
    for entry in dataset_manifest.entries:
        group_value = _group_value(entry, group_field)
        if group_value is None:
            raise ValueError(
                f"dataset entry {entry.sample_id} is missing group field {group_field!r}"
            )
        groups.setdefault(group_value, []).append(dataset_manifest.sample_name(entry))

    if len(groups) < 2:
        raise ValueError(
            f"group field {group_field!r} must have at least two distinct values, "
            f"got {sorted(groups)}"
        )

    all_ids = list(dataset_manifest.sample_names())
    assignments = []
    for group_value in sorted(groups):
        val_ids = sorted(groups[group_value])
        val_set = set(val_ids)
        train_ids = sorted(sample_id for sample_id in all_ids if sample_id not in val_set)
        if not train_ids:
            raise ValueError(
                f"group field {group_field!r} produced an empty training split for "
                f"held_out_group={group_value!r}"
            )
        assignments.append(
            SplitAssignment(
                name=f"holdout-{group_field}-{group_value}",
                train_ids=train_ids,
                val_ids=val_ids,
                metadata={"held_out_group": group_value},
            )
        )

    manifest = SplitManifest(
        dataset_id=dataset_manifest.dataset_id,
        strategy="leave_one_group_out",
        group_field=group_field,
        assignments=assignments,
    )
    manifest.write_yaml(path)
    return manifest


def _group_value(entry, group_field: str) -> str | None:
    value = getattr(entry, group_field, None)
    if value is None:
        value = entry.extra.get(group_field)
    if value is None:
        return None
    text = str(value).strip()
    if text and group_field == "source_lab":
        return source_lab_group(text)
    return text or None
