"""Derive slide identity from a delivered annotation sample-folder name by stripping its
trailing field-of-view suffix (``-ImageNNN`` or ``_w_PosNNN``) so leave-one-slide-out
splits group fields from the same slide.
"""

from __future__ import annotations

import re

ANNOTATION_SLIDE_ID_RECIPE_ID = "annotation-folder-fov-strip-v1"
"""Stable identifier for the slide-id derivation rule.

Recorded as the ``slide_id_source_recipe_id`` next to a
``filename_regex`` source so the derived slide id is traceable to the
exact rule that produced it.
"""

# ``-Image`` for the Control/Patient deliveries, ``_w_Pos`` for the
# glucose-series deliveries; both followed by the numeric field-of-view
# index and anchored to the end of the name.
_FOV_SUFFIX_RE: re.Pattern[str] = re.compile(r"(?:-Image|_w_Pos)\d+$")


def derive_slide_id(sample_folder_name: str) -> str:
    """Strip surrounding whitespace and the trailing ``-ImageNNN`` or ``_w_PosNNN``
    field-of-view token from ``sample_folder_name`` and return the slide id.

    Raises ``ValueError`` if the name is empty, carries neither token, or consists
    solely of the token.
    """

    name = sample_folder_name.strip()
    if not name:
        raise ValueError("sample folder name is empty; cannot derive a slide id")
    stripped = _FOV_SUFFIX_RE.sub("", name)
    if stripped == name or not stripped:
        raise ValueError(
            "sample folder name "
            f"{sample_folder_name!r} carries no recognized field-of-view "
            "token ('-ImageNNN' or '_w_PosNNN'); cannot derive a slide id"
        )
    return stripped


__all__ = [
    "ANNOTATION_SLIDE_ID_RECIPE_ID",
    "derive_slide_id",
]
