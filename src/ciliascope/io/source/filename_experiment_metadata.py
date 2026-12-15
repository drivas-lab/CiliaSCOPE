"""Filename-only experiment metadata inference."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_CHLORAL = re.compile(r"^(?P<condition>.+?)_Well(?P<well>[1-9][0-9]*)Image(?P<field>[1-9][0-9]*)$")
_ALL_FIELDS = ("condition", "replicate", "field")


@dataclass(frozen=True)
class FilenameMetadataInference:
    """Inferred ``condition``, ``replicate`` (``Well<n>``), ``field`` (``Image<n>``),
    ``recipe_id``, and ``missing_fields`` from one image name.
    """

    condition: str | None
    replicate: str | None
    field: str | None
    recipe_id: str | None
    missing_fields: tuple[str, ...]

    @property
    def complete(self) -> bool:
        """Whether the name states every field."""
        return not self.missing_fields


def infer_filename_experiment_metadata(name: str) -> FilenameMetadataInference:
    """Match ``name`` (or its stem) against ``<condition>_Well<n>Image<m>`` (positive
    integers, no leading zeros), returning all fields missing if unmatched.
    """

    match = _CHLORAL.fullmatch(name)
    if match is None:
        match = _CHLORAL.fullmatch(Path(name).stem)
    if match is None:
        return FilenameMetadataInference(
            condition=None,
            replicate=None,
            field=None,
            recipe_id=None,
            missing_fields=_ALL_FIELDS,
        )
    return FilenameMetadataInference(
        condition=match.group("condition"),
        replicate=f"Well{match.group('well')}",
        field=f"Image{match.group('field')}",
        recipe_id="chloral_well_image",
        missing_fields=(),
    )
