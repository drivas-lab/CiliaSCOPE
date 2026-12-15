"""Group images by acquisition context so held-out splits keep correlated fields on one
side. Infers ``slide_id``, ``acquisition_prefix``, or ``image_key``. ``source_lab``
is opt-in, and image-level splits are refused when sample IDs look like numbered
siblings (:func:`evident_siblings`).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence

from ciliascope.contracts.provenance import source_lab_group

SLIDE_KEY = "slide_id"
PREFIX_KEY = "acquisition_prefix"
IMAGE_KEY = "image_key"
SOURCE_LAB_KEY = "source_lab"
GROUPING_KEYS = (SLIDE_KEY, PREFIX_KEY, IMAGE_KEY, SOURCE_LAB_KEY)
# The groupings a job may ask for by name rather than take as inferred.
CHOSEN_GROUPING_KEYS = (SOURCE_LAB_KEY,)

# A stage-position or capture-number suffix as microscope software writes it:
# "Pos002", "_Position 3", ".field12", "-FOV4", "_site7", "_XY03", "-Image004".
_POSITION_SUFFIX = re.compile(r"^(?P<prefix>.+?)[._\- ]+(?:pos|position|field|fov|site|xy|image)[._\- ]?\d+$",
                              re.IGNORECASE)
_TRAILING_NUMBER = re.compile(r"[._\- ]*\d+$")


def acquisition_prefix(sample_id: str) -> str:
    """Strip a trailing stage-position or capture-number suffix (separator +
    ``pos|position|field|fov|site|xy|image`` + digits, case-insensitive) from
    ``sample_id``, returning the unchanged ID if none matches.
    """

    match = _POSITION_SUFFIX.match(sample_id)
    return match.group("prefix") if match else sample_id


def has_position_suffix(sample_id: str) -> bool:
    """Whether ``sample_id`` ends in a suffix :func:`acquisition_prefix` removes."""
    return _POSITION_SUFFIX.match(sample_id) is not None


def choose_grouping_key(slide_ids: Mapping[str, str | None]) -> str:
    """Infer the finest grouping recorded by every image: ``slide_id`` if all carry one,
    else ``acquisition_prefix`` if any has a position suffix, else ``image_key``.

    ``source_lab`` is never inferred and must be requested explicitly.
    """

    if slide_ids and all(value for value in slide_ids.values()):
        return SLIDE_KEY
    if any(has_position_suffix(sample_id) for sample_id in slide_ids):
        return PREFIX_KEY
    return IMAGE_KEY


def group_of(
    key: str,
    sample_id: str,
    slide_id: str | None,
    *,
    image_key: str | None = None,
    source_lab: str | None = None,
) -> str | None:
    """Return one image's group under ``key`` (``GROUPING_KEYS``), or ``None`` if the
    slide or lab is unrecorded.

    ``source_lab`` normalizes case and whitespace via
    :func:`~ciliascope.contracts.provenance.source_lab_group` so variants stay
    together. Raises ``ValueError`` for unknown keys or ``image_key`` grouping
    without ``image_key``.
    """
    if key == SOURCE_LAB_KEY:
        return None if source_lab is None else source_lab_group(source_lab)
    if key == SLIDE_KEY:
        return slide_id
    if key == PREFIX_KEY:
        return acquisition_prefix(sample_id)
    if key == IMAGE_KEY:
        if image_key is None:
            raise ValueError("image grouping requires an image key")
        return image_key
    raise ValueError(f"grouping key must be one of {list(GROUPING_KEYS)}, got {key!r}")


def evident_siblings(sample_ids: Sequence[str]) -> tuple[str, ...]:
    """Return sorted sample IDs that end in digits (after optional ``.``, ``_``, ``-``,
    or space) and share their stem with at least one other ID.
    """

    stems: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        stem = _TRAILING_NUMBER.sub("", sample_id)
        if stem != sample_id:
            stems[stem].append(sample_id)
    return tuple(sorted(s for members in stems.values() if len(members) > 1 for s in members))


__all__ = [
    "CHOSEN_GROUPING_KEYS",
    "GROUPING_KEYS",
    "IMAGE_KEY",
    "PREFIX_KEY",
    "SLIDE_KEY",
    "SOURCE_LAB_KEY",
    "acquisition_prefix",
    "choose_grouping_key",
    "evident_siblings",
    "group_of",
    "has_position_suffix",
]
