"""Masks objects named in a sentence: by number when few, by count when many.

A selection made with Ctrl+click can hold dozens of cilia. Up to three are
named ("cilia 3, 5 and 8") so the person can find them on the canvas; past
three, the sentence gives the count ("12 cilia"), since a row of numbers
with "and 9 more" after it names nothing the person can act on.
"""

from __future__ import annotations

from collections.abc import Iterable

from ciliascope.name_lists import some_names

OBJECTS_NAMED = 3
"""How many objects a sentence names before it counts them instead."""

_PLURALS = {"cilium": "cilia", "nucleus": "nuclei", "basal body": "basal bodies"}


def plural_noun(noun: str, count: int) -> str:
    """``noun`` for one object, its plural for any other count."""

    return noun if count == 1 else _PLURALS.get(noun, f"{noun}s")


def objects_phrase(noun: str, ids: Iterable[object]) -> str:
    """``cilium 3``, ``cilia 3 and 5``, ``cilia 3, 5 and 8``, or ``12 cilia``."""

    names = [str(value) for value in ids]
    if len(names) > OBJECTS_NAMED:
        return f"{len(names)} {plural_noun(noun, len(names))}"
    return f"{plural_noun(noun, len(names))} {some_names(names)}"


def count_phrase(noun: str, count: int) -> str:
    """``1 cilium``, ``2 cilia``."""

    return f"{count} {plural_noun(noun, count)}"
