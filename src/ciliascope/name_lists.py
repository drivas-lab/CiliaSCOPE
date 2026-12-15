"""Naming a few items of a collection in a sentence and counting the rest.

A folder can hold hundreds of images. A sentence that names every image left
unmeasured, every folder with unconfirmed stains or every package left out of
training grows with the folder until it buries the panel it sits in. Every
sentence the plugin shows that names the items of a collection names at most
the first few through :func:`some_names` and says how many more there are;
the full set is in the table, image list or CSV the sentence is about.
"""

from __future__ import annotations

from collections.abc import Iterable

# How many items a sentence names before it counts the rest.
NAMES_SHOWN = 3
# How many a tooltip names: it is read on request, so it may say more, but it
# still has to fit on the screen.
TOOLTIP_NAMES_SHOWN = 20
# How many groups, replicates or runs of one comparison a sentence names. Their
# number is set by the experiment's design, not by the size of a folder, and a
# statistical notice that leaves one unnamed does not say what it is about.
DESIGN_NAMES_SHOWN = 20


def some_names(
    names: Iterable[object], *, shown: int = NAMES_SHOWN, separator: str = ", ", rest: str = ""
) -> str:
    """The first ``shown`` of ``names`` in the order given, then "and N more".

    ``[]`` gives ``""``, ``["a"]`` gives ``"a"``, ``["a", "b"]`` gives
    ``"a and b"``, ``["a", "b", "c"]`` gives ``"a, b and c"`` and 240 names
    give ``"a, b, c and 237 more"``. Only a comma-separated list closes with
    "and" when it names every item; with any other separator the items are
    joined as they are. With a separator that breaks lines, the count of the
    rest is a line of its own. Each item is shown as ``str`` gives it.

    ``rest`` names what the uncounted items are ("and 2 more reasons") where
    the items are themselves lists and a bare count could be read as counting
    the wrong thing.
    """

    items = [str(name) for name in names]
    if len(items) > shown:
        counted = f"and {len(items) - shown} more" + (f" {rest}" if rest else "")
        head = separator.join(items[:shown])
        return f"{head}\n{counted}" if "\n" in separator else f"{head} {counted}"
    if separator == ", " and len(items) > 1:
        return f"{', '.join(items[:-1])} and {items[-1]}"
    return separator.join(items)
