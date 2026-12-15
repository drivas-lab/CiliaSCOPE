"""Row-construction helpers for measurement CSV output."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def python_scalar(value: object) -> object:
    """Convert numpy scalars/0-d arrays to native Python types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value


def assign_if_present(
    row: dict[str, object],
    column: str,
    value: object,
    *,
    overwrite: bool = False,
) -> None:
    """Set *column* in *row* if the column exists and is None (or overwrite is True)."""
    if column in row and (row[column] is None or overwrite):
        row[column] = python_scalar(value)


def copy_declared_scalars(
    row: dict[str, object],
    values: Mapping,
    *,
    allowed_columns: tuple[str, ...] | None = None,
    overwrite: bool = False,
) -> bool:
    """Copy scalar values from *values* into *row* for declared columns only."""
    allowed = set(row) if allowed_columns is None else set(allowed_columns)
    copied = False
    for key, value in values.items():
        if key in row and key not in allowed:
            raise ValueError(f"undeclared scalar column {key!r}")
        if key in row and key in allowed:
            assign_if_present(row, key, python_scalar(value), overwrite=overwrite)
            copied = True
    return copied
