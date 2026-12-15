"""Identity and provenance presentation helpers for the sample loader.

Every map here is keyed by a sample-package metadata-source value, the same
value the loader records and writes to the package; the map only supplies
the short row-label suffix and the tooltip prose shown for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SourceSurface = Literal[
    "sample_id", "slide_id", "experiment_id", "annotator", "metadata"
]

AnnotatorOrigin = Literal["preference", "entered", "loaded"]
"""Where the loader's current annotator came from.

``"preference"`` follows the annotator name saved in Settings and is
re-seeded when that preference changes; ``"entered"`` was typed in the loader
and is saved back to Settings; ``"loaded"`` arrived with the sample
(package metadata or an annotation manifest) and is left alone. All three
record the annotator under an ordinary metadata source; the origin only
governs how the loader keeps the field in step with Settings.
"""

SLIDE_ID_NOT_INFERRED_TOOLTIP = "Not in the file name"


@dataclass(frozen=True)
class SourceAttributionPresentation:
    label: str
    tooltip: str


# Only a value the person entered is marked on the row label. A value read
# from the file name, or one whose source is not recorded, reads as the bare
# field name; the tooltip says which and asks the person to check it.
_SAMPLE_ID_SOURCE_PRESENTATION: dict[str, tuple[str, str]] = {
    "filename_regex": ("", "From the file name"),
    "user_supplied": ("entered", "Typed by you"),
    "legacy_unattested": ("", "Where this name came from is not recorded. Check it."),
}

_SLIDE_ID_SOURCE_PRESENTATION: dict[str, tuple[str, str]] = {
    "filename_regex": ("", "From the file name"),
    "user_supplied": ("entered", "Typed by you"),
    "legacy_unattested": ("", "Where this name came from is not recorded. Check it."),
}

_EXPERIMENT_ID_SOURCE_PRESENTATION: dict[str, tuple[str, str]] = {
    "experiment_manifest": ("saved", "From the run's saved details"),
    "leica_sidecar": ("from .xlef", "From the Leica project file"),
    "filename_regex": ("", "From the file name"),
    "folder_name": ("from folder", "From the folder name"),
    "user_supplied": ("entered", "Typed by you"),
    "legacy_unattested": ("", "Where this name came from is not recorded. Check it."),
}

_ANNOTATOR_SOURCE_PRESENTATION: dict[str, tuple[str, str]] = {
    "user_supplied": ("entered", "Typed by you"),
    "legacy_unattested": ("", "Where this name came from is not recorded. Check it."),
}

METADATA_FIELD_SOURCE_PRESENTATION: dict[str, tuple[str, str]] = {
    "folder_name": ("from folder name", "From the folder name"),
    "folder_name_recipe_derived": ("from folder recipe", "Worked out from the folder name"),
    "filename_regex": ("from filename", "From the file name"),
    "ome_xml": ("from OME-XML", "From the image file's OME metadata"),
    "tiff_metadata_baseline": ("from TIFF tag", "From the image file"),
    "imagej_metadata": ("from ImageJ", "From the image file's ImageJ metadata"),
    "sidecar": ("from sidecar", "From sample_metadata.yaml beside the images"),
    "leica_sidecar": ("from Leica sidecar", "From the Leica acquisition file"),
    "experiment_manifest": ("from experiment", "From the run's saved details"),
    "loader_vendor": ("from vendor", "Guessed from the file naming"),
    "user_supplied": ("entered", "Typed by you"),
    "legacy_unattested": ("", "Where this value came from is not recorded. Check it."),
    "inherited_from_batch_defaults": ("inherited", "From the run defaults"),
    "user_overridden_from_inherited": ("overridden", "Typed by you over the run defaults"),
}

_SOURCE_PRESENTATIONS: dict[SourceSurface, dict[str, tuple[str, str]]] = {
    "sample_id": _SAMPLE_ID_SOURCE_PRESENTATION,
    "slide_id": _SLIDE_ID_SOURCE_PRESENTATION,
    "experiment_id": _EXPERIMENT_ID_SOURCE_PRESENTATION,
    "annotator": _ANNOTATOR_SOURCE_PRESENTATION,
    "metadata": METADATA_FIELD_SOURCE_PRESENTATION,
}

_EMPTY_SOURCES_BY_SURFACE: dict[SourceSurface, set[str]] = {
    "sample_id": {""},
    "slide_id": {""},
    "experiment_id": {""},
    "annotator": {""},
    "metadata": {""},
}


def present_source_attribution(
    surface: SourceSurface,
    base_label: str,
    source_string: str,
) -> SourceAttributionPresentation:
    if source_string in _EMPTY_SOURCES_BY_SURFACE[surface]:
        return SourceAttributionPresentation(label=base_label, tooltip="")
    suffix, tooltip = _SOURCE_PRESENTATIONS[surface].get(source_string, ("", ""))
    return SourceAttributionPresentation(
        label=f"{base_label} ({suffix})" if suffix else base_label,
        tooltip=tooltip,
    )


_ANNOTATOR_PREFERENCE_PRESENTATION: tuple[str, str] = ("saved", "From Settings")


def present_annotator_attribution(
    source_string: str,
    origin: AnnotatorOrigin,
) -> SourceAttributionPresentation:
    """Row label and tooltip for the annotator field.

    An annotator taken from the Settings preference reads as saved rather
    than entered, although both are recorded as ``user_supplied``.
    """

    if origin == "preference" and source_string:
        suffix, tooltip = _ANNOTATOR_PREFERENCE_PRESENTATION
        return SourceAttributionPresentation(
            label=f"Annotator ({suffix})", tooltip=tooltip
        )
    return present_source_attribution("annotator", "Annotator", source_string)
