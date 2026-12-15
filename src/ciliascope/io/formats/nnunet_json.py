"""nnU-Net interchange JSON encoders.

CiliaSCOPE authors its own metadata as YAML, and this is the only module
that imports the standard library ``json``, because nnU-Net v2's wire
format is strict JSON: ``dataset.json`` and ``splits_final.json`` are read
upstream via ``json.load`` from ``nnunetv2/utilities/json_export.py``,
``nnunetv2/training/dataloading/utils.py``, and the planner. YAML cannot be
substituted on those filenames. Keep this module to nnU-Net's documented
interchange; anything else CiliaSCOPE writes stays YAML.

Reading needs no JSON: YAML is a superset of JSON for these flat
structures, so adapters that read upstream-authored ``dataset.json`` /
``plans.json`` use ``ciliascope.io.yaml_files.read_yaml_document``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

# Two spaces, matching the YAML metadata these files sit alongside.
# nnU-Net's ``json.load`` accepts any indentation, so this is reader
# convenience rather than a wire-format requirement.
_INDENT = 2


def dump_nnunet_dataset_json(payload: Mapping[str, object], path: str | Path) -> None:
    """Write ``dataset.json`` for an nnU-Net v2 raw-dataset folder.

    Parameters
    ----------
    payload : Mapping[str, object]
        The ``dataset.json`` content; keys must be non-empty strings.
    path : str | Path
        Destination file; parent directories are created.

    Raises
    ------
    TypeError
        If ``payload`` is not a mapping or a key is not a non-empty string.

    Notes
    -----
    ``sort_keys=True`` makes the content deterministic across runs. The
    text ends with a newline, following POSIX text-file convention. The
    file is written in text mode, so its line endings are the platform's:
    LF on POSIX, CRLF on Windows.
    """
    _validate_payload_mapping(payload, "dataset.json payload")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), sort_keys=True, indent=_INDENT)
    path.write_text(text + "\n", encoding="utf-8")


def dump_nnunet_splits_final_json(
    payload: Sequence[Mapping[str, Sequence[str]]],
    path: str | Path,
) -> None:
    """Write ``splits_final.json`` to inject CiliaSCOPE splits into nnU-Net.

    Parameters
    ----------
    payload : Sequence[Mapping[str, Sequence[str]]]
        One mapping per fold, in fold order, each with ``train`` and
        ``val`` lists of case identifiers.
    path : str | Path
        Destination file; parent directories are created.

    Raises
    ------
    TypeError
        If ``payload`` is not a sequence of mappings, or a ``train`` /
        ``val`` value is not a sequence of non-empty strings.
    ValueError
        If a fold lacks ``train`` or ``val``, a side repeats a case
        identifier, or a case is in both ``train`` and ``val``.

    Notes
    -----
    The upstream format is a JSON list of fold dictionaries, each with
    ``train`` and ``val`` keys mapping to lists of case identifiers. The
    list index is the fold number nnU-Net's trainer reads from the
    ``-f`` CLI argument.

    Order is part of the contract: list position is the fold id, and the
    ``train`` and ``val`` lists are written in caller order rather than
    sorted, because upstream consumes them in order for seeded shuffles
    and deterministic batch sampling. Only keys within each fold mapping
    are sorted.
    """
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise TypeError(
            "splits_final.json payload must be a sequence of fold mappings"
        )
    folds: list[dict[str, list[str]]] = []
    for index, fold in enumerate(payload):
        if not isinstance(fold, Mapping):
            raise TypeError(
                f"splits_final.json fold {index} must be a mapping with "
                "'train' and 'val' keys"
            )
        missing = sorted({"train", "val"} - set(fold))
        if missing:
            raise ValueError(
                f"splits_final.json fold {index} is missing required keys "
                f"{missing}"
            )
        train_ids = _normalize_case_id_sequence(fold["train"], index, "train")
        val_ids = _normalize_case_id_sequence(fold["val"], index, "val")
        overlap = sorted(set(train_ids) & set(val_ids))
        if overlap:
            raise ValueError(
                f"splits_final.json fold {index} has overlap between "
                f"train and val ids: {overlap}"
            )
        folds.append({"train": train_ids, "val": val_ids})

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(folds, sort_keys=True, indent=_INDENT)
    path.write_text(text + "\n", encoding="utf-8")


def _validate_payload_mapping(payload: Mapping[str, object], label: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{label} must be a mapping")
    for key in payload:
        if not isinstance(key, str) or key == "":
            raise TypeError(f"{label} keys must be non-empty strings")


def _normalize_case_id_sequence(
    raw: Sequence[str],
    fold_index: int,
    side: str,
) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError(
            f"splits_final.json fold {fold_index} '{side}' must be a list of "
            "case identifier strings"
        )
    ids: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item == "":
            raise TypeError(
                f"splits_final.json fold {fold_index} '{side}' entries must "
                "be non-empty strings"
            )
        ids.append(item)
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"splits_final.json fold {fold_index} '{side}' has duplicate "
            "case identifiers"
        )
    return ids
