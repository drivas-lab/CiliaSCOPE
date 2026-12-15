"""Derive grouping metadata from an operator-prefixed sample id.

Recognize the full operator, cell line, replicate, slide, condition and
well convention. An arbitrary image name is not evidence of a replicate.
"""

from __future__ import annotations

import re


_NAME = re.compile(
    r"[^_]+_(?P<cell_line>[^_]+)_(?:[^_]+_)*"
    r"(?P<biological_replicate_id>Replicate[0-9]+)_Slide[0-9]+_"
    r"(?P<condition>.+)\.(?P<well_id>[^.]+)\.[^.]+"
)


def parse_operator_prefixed_sample_id(sample_id: str) -> dict[str, str | None]:
    """Draft metadata only if the entire sample identifier fits the convention."""
    match = _NAME.fullmatch(sample_id)
    if match is None:
        return dict.fromkeys(_NAME.groupindex)
    return match.groupdict()
