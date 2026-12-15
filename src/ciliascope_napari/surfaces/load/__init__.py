"""Sample-loader section package."""

from __future__ import annotations

from ciliascope_napari.shared.layers.schema_editing import apply_schema_editing_defaults
from ciliascope_napari.surfaces.load.pixel_size import (
    _PIXEL_SIZE_SUGGESTIONS_UM,
    _SOURCE_LABEL,
)
from ciliascope_napari.surfaces.load.section import SampleLoaderSection

__all__ = [
    "SampleLoaderSection",
    "_PIXEL_SIZE_SUGGESTIONS_UM",
    "_SOURCE_LABEL",
    "apply_schema_editing_defaults",
]
