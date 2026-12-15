"""Row ingestion, tick labels and provenance tables shared by the plot modules."""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence

from ciliascope.contracts.validators import (
    require_finite_float,
    require_text_without_control_chars,
)


def _condition_tick_labels(
    conditions: Sequence[str],
    *,
    max_line_chars: int = 14,
) -> tuple[str, ...]:
    return tuple(
        _condition_tick_label(condition, max_line_chars=max_line_chars)
        for condition in conditions
    )


def _condition_tick_label(condition: str, *, max_line_chars: int) -> str:
    validated = require_text_without_control_chars(condition, "condition")
    display = " ".join(validated.replace("_", " ").split())
    if len(display) <= max_line_chars:
        return display
    return "\n".join(
        textwrap.wrap(
            display,
            width=max_line_chars,
            # A group name is a word the scientist chose; splitting it mid-word
            # ("negativeContro" / "l") reads as a different name.
            break_long_words=False,
            break_on_hyphens=True,
        )
    )


def rows_from_mappings[R](
    rows: Iterable[Mapping[str, object]],
    *,
    text_fields: Sequence[str],
    numeric_fields: Sequence[str],
    build: Callable[[dict[str, object]], R],
) -> tuple[R, ...]:
    """Pass only declared fields to the figure builder in input order. Require nonblank
    text without controls and finite numbers excluding booleans. Missing or null
    fields raise KeyError.
    """

    built: list[R] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each row must be a mapping")
        for name in (*text_fields, *numeric_fields):
            if name not in row or row[name] is None:
                raise KeyError(name)
        fields: dict[str, object] = {}
        for name in text_fields:
            fields[name] = require_text_without_control_chars(row[name], name)
        for name in numeric_fields:
            fields[name] = require_finite_float(row[name], name)
        built.append(build(fields))
    return tuple(built)


def canonical_table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Encode the provenance table used for a figure’s SHA-256 digest.

    Parameters
    ----------
    header : Sequence[str]
        Column names in canonical order.
    rows : Iterable[Sequence[object]]
        Cell sequences in the order to encode.

    Returns
    -------
    str
        Tab-separated lines joined by newline characters without a trailing newline.

    Raises
    ------
    TypeError
        A cell is neither text, a flag, an integer nor a float.

    Notes
    -----
    One header line, then one line per row. Every figure encodes its cells the
    same way, so a digest is comparable across figures and stable from one run
    to the next: text as written, a flag as ``true``/``false``, an integer in
    decimal, and a float as its exact hexadecimal form, which round-trips
    without the rounding a decimal rendering would introduce.
    """

    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join(_canonical_cell(value) for value in row))
    return "\n".join(lines)


def _canonical_cell(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return value.hex()
    raise TypeError(
        f"a provenance table cell must be text, a flag, or a number, got {type(value).__name__}"
    )


__all__ = [
    "_condition_tick_labels",
    "canonical_table",
    "rows_from_mappings",
]
