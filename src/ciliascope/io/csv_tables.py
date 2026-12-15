"""Reading and writing CSV tables.

Every table the package writes has the same byte form: UTF-8, a header row
naming the columns in a fixed order, and ``\\n`` line endings on every
platform. The bytes of a table therefore depend only on its rows, so a table
hashed on Windows and on Linux gives the same digest. (Python's ``csv``
module ends lines with ``\\r\\n`` unless told otherwise.) A table is replaced
in one rename, so a reader never sees half of it.

Cells are written as the ``csv`` module writes them: ``None`` as an empty
cell, anything else as ``str(value)``. How a number is spelled is the
caller's decision, made before the row reaches this module. A flag is a
Python ``bool``, so it is written ``True`` or ``False``, and
:func:`parse_flag_cell` reads exactly those two spellings back. Measurement
rows, whose values may still be NumPy scalars, go through
:func:`write_measurement_rows_csv`, which writes each one as the Python number
it holds.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np

from ciliascope.io.atomic import atomic_open, atomic_write_bytes


def parse_flag_cell(text: str) -> bool | None:
    """Read a flag cell written as ``True`` or ``False``; anything else is ``None``.

    Parameters
    ----------
    text : str
        The cell text. Surrounding whitespace is ignored.

    Returns
    -------
    bool | None
        ``True`` or ``False`` for exactly those spellings; ``None`` for any
        other text (``true``, ``1``, ``yes``, an empty cell), which is not a
        flag this package wrote. The caller refuses it with its own context
        rather than guessing what it meant.
    """

    text = text.strip()
    if text == "True":
        return True
    if text == "False":
        return False
    return None


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Return every data row of a CSV table keyed by its header."""

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@contextmanager
def open_csv_table(
    path: str | Path,
    columns: Sequence[str],
    *,
    extra_keys: Literal["raise", "ignore"] = "raise",
) -> Iterator[csv.DictWriter]:
    """Yield a row writer for a table replacing ``path`` when the block ends.

    Parameters
    ----------
    path : str | Path
        The table to replace.
    columns : Sequence[str]
        Header, in column order.
    extra_keys : {"raise", "ignore"}
        What a row key outside ``columns`` does: ``"raise"`` makes the
        writer raise ``ValueError``; ``"ignore"`` drops the key, for callers
        whose rows carry more than the table shows.

    Yields
    ------
    csv.DictWriter
        A writer whose header is already written. A column a row lacks is
        written empty. If the block raises, ``path`` is left as it was.
    """

    with atomic_open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            extrasaction=extra_keys,
            lineterminator="\n",
        )
        writer.writeheader()
        yield writer


def write_csv_rows(
    path: str | Path,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, object]],
    *,
    extra_keys: Literal["raise", "ignore"] = "raise",
) -> None:
    """Atomically write rows under header columns as UTF-8 LF CSV, or write a zero-byte
    file when columns is empty.

    Missing columns serialize as empty cells, and extra row keys raise ValueError
    (leaving path unchanged) unless extra_keys is "ignore".
    """

    if not columns:
        atomic_write_bytes(path, b"")
        return
    with open_csv_table(path, columns, extra_keys=extra_keys) as writer:
        writer.writerows(rows)


def write_measurement_rows_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, object]],
    columns: tuple[str, ...],
) -> Path:
    """Write UTF-8 CSV atomically with the requested columns. Ignore extra keys, unwrap
    NumPy scalars and leave missing values blank. Package-derived tables need the
    measurement writer’s annotator check.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_csv_rows(destination, columns, _measurement_cells(rows, columns))
    return destination


def _measurement_cells(
    rows: Iterable[Mapping[str, object]], columns: tuple[str, ...]
) -> Iterator[dict[str, object]]:
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError(f"expected mapping row, got {type(row).__name__}")
        yield {column: _csv_cell(row.get(column)) for column in columns}


def _csv_cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value
