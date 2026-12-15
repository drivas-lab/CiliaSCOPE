"""Public provenance and metadata-source vocabulary for sample-package contracts.

Owns the pixel-size and metadata provenance enums, the metadata-source
value tuple, the annotation-layer-status enum, and the placeholder-
provenance and annotator-identity predicates that downstream code (the
napari load and review-export surfaces, the analysis and export verbs,
the io reader/writer layer) imports directly. These are stable wire keys
and CSV/Literal vocabulary; their string values appear in sample.yaml on
disk and must never be renamed.

This module is a leaf: it imports nothing from the schema modules
(``sample_package``, ``training_datasets``) or from the
``validators`` field-level helpers, so both of those can build on it
without a cycle.
"""

from __future__ import annotations

from typing import Literal

PixelSizeSource = Literal[
    "tiff_metadata_ome",
    "tiff_metadata_ome_pitch_corrected",
    "tiff_metadata_baseline",
    "imagej_metadata",
    "leica_xml",
    "keyence_xml",
    "annotation_yaml",
    "sample_metadata_yaml",
    "user_supplied",
    "user_supplied_folder",
]
"""Pixel-size provenance recorded on SamplePackage.

``tiff_metadata_ome`` and ``tiff_metadata_baseline`` come from the
imaged TIFF itself (the OME-XML block or the baseline resolution
tags). ``tiff_metadata_ome_pitch_corrected`` is the OME-XML value
corrected for the pixel-count divisor: the block's X and Y were each a
centre-to-centre length divided by the pixel count instead of the number
of pixel pitches (as Bio-Formats before 5.3.3 wrote Leica images), so
each was multiplied by ``N / (N - 1)`` for its own count, after which they
agree. A square block shows no such disagreement, so its value is corrected
only when the Leica sidecar beside the image contradicts it as stated and
agrees with it times ``N / (N - 1)``.

``imagej_metadata`` is the pixel size ImageJ stated in the TIFF it saved:
resolution tags in pixels per unit, with the unit named in the ImageJ block
of the image description. ``leica_xml`` covers the Leica LAS sidecar
family: both the verbose ``_Properties.xml`` form (per-image MetaData) and
the compact ``.xlif`` / ``.xml`` forms (whole-project Metadata and
per-image MetaData), since the source string identifies the family, not the
specific file. ``keyence_xml`` covers the Keyence BZ-X metadata block the
vendor appends to the TIFF after the image data (there is no separate
sidecar file); pixel size is parsed from the embedded field-of-view in
nanometers over the captured pixel count.

``annotation_yaml`` is the ``pixel_size_um`` field written into the
annotation manifest delivered alongside an annotated sample.
``sample_metadata_yaml`` is the optional
``pixel_size_um`` field on the cohort sidecar, which ``MetadataSource``
names ``"sidecar"``; this enum spells it after the file because its other
values name files too. ``user_supplied`` is the loader spinbox entered by
hand for the one image. ``user_supplied_folder`` is a value a person entered
once for a whole folder, used for every image of it that has no value
entered on its own: an image whose files state no pixel size, whose sources
conflict, or whose stated value disagrees with the folder's, the stated
values then kept beside it. An image whose stated value agrees with the
folder's within the two values' rounding keeps its own value and source."""
MetadataSource = Literal[
    "folder_name",
    "folder_name_recipe_derived",
    "filename_regex",
    "ome_xml",
    "tiff_metadata_baseline",
    "imagej_metadata",
    "sidecar",
    "leica_sidecar",
    "experiment_manifest",
    "annotation_manifest",
    "user_supplied",
    "inherited_from_batch_defaults",
    "user_overridden_from_inherited",
    "loader_vendor",
    "legacy_unattested",
]
"""Provenance for metadata fields on SamplePackage.

These values appear in sample.yaml on disk; never rename them. A manifest may
carry a cohort entry such as ``condition_source: sidecar``, and the loader
reads it. A written ``sample.yaml`` records a field's source in its
``metadata_sources`` block only in two cases: a recipe-derived source
(``folder_name``, ``folder_name_recipe_derived``, ``filename_regex``) on a
field a recipe can fill, and the source of the instrument fields
(``microscope``, ``objective``) whatever it is, because the instrument is the
grouping key of a leave-one-microscope-out split. Every other field's source
is in-memory state behind the load-tab attribution badge, so a reopened
package reads it back as ``legacy_unattested``.

``"sidecar"`` is the lab's cohort ``sample_metadata.yaml`` beside the image
(which ``PixelSizeSource`` calls ``"sample_metadata_yaml"``); the two enums are
independent. ``"leica_sidecar"`` is a file the Leica LAS acquisition software
wrote beside the image: the per-image properties sidecar that names the
microscope and objective, or the ``.xlef`` project file that names the
experiment. The two are kept apart because a sample-metadata value is the
lab's own statement, while a Leica value is the instrument's record.

``"experiment_manifest"`` is the experiment metadata manifest the Load
images step keeps for an image folder (the experiment's id, label, factors
and per-image structure). It is a third file, distinct from both of the above: its values
are the lab's statement about the experiment as a whole rather than about one
image, so an experiment id read from it names this source rather than
``"sidecar"``.

``"folder_name"`` is a value lifted verbatim from a folder name and
``"filename_regex"`` one captured by a named filename pattern.
``"folder_name_recipe_derived"`` marks a value a folder-name recipe
*synthesized* from one or more captures rather than lifted verbatim (a
``condition`` assembled from the captured glucose and insulin doses, for
example), so a reader can tell a value that exists verbatim on disk from one
the recipe constructed; it always names the producing recipe in
``source_recipe_id``.

``"inherited_from_batch_defaults"`` is a value filled from per-folder
batch-metadata defaults rather than entered for the one image. Nothing in
the tool assigns it; it is read from a manifest that records it, and
displayed and exported as read. ``"user_overridden_from_inherited"`` is a
field carrying an inherited source that a person then edited by hand: an
edit to such a field takes this source, where an edit to any other field
takes ``"user_supplied"``.

``"ome_xml"`` is reserved for a genuine OME-XML block,
``"tiff_metadata_baseline"`` for the baseline TIFF tags (Software, DateTime),
and ``"imagej_metadata"`` for an ImageJ ImageDescription block, so a value
lifted from the Software tag cannot claim OME-XML provenance it never had.

``"annotation_manifest"`` is a value read from the ``annotation.yaml``
delivered alongside an annotated sample; it backs the annotator identity
recovered when that annotation is imported into a canonical sample package.

``"loader_vendor"`` marks a value inferred from the acquisition-vendor channel
convention that claimed the file set (a Leica or Keyence channel-sibling load
whose TIFF carries no Software or OME microscope tag). It backs only the
in-memory ``microscope_source`` ladder and is never lifted from an on-disk
field.

``"legacy_unattested"`` is read-only: it marks a metadata value whose
manifest records no source for it. The manifest writer never writes it: the
value is written with no source and reads back as ``"legacy_unattested"``."""
METADATA_SOURCE_VALUES: tuple[str, ...] = (
    "folder_name",
    "folder_name_recipe_derived",
    "filename_regex",
    "ome_xml",
    "tiff_metadata_baseline",
    "imagej_metadata",
    "sidecar",
    "leica_sidecar",
    "experiment_manifest",
    "annotation_manifest",
    "user_supplied",
    "inherited_from_batch_defaults",
    "user_overridden_from_inherited",
    "loader_vendor",
    "legacy_unattested",
)

METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID: frozenset[str] = frozenset(
    {"filename_regex", "folder_name", "folder_name_recipe_derived"}
)
METADATA_SOURCES_REQUIRING_RECIPE_ID: frozenset[str] = frozenset(
    {"filename_regex", "folder_name_recipe_derived"}
)
"""Which metadata sources may, and which must, name the recipe that produced them.

A value lifted verbatim from a folder name can be re-verified against the
folder, so ``folder_name`` may name its recipe but does not have to.
``filename_regex`` and ``folder_name_recipe_derived`` name values that exist
nowhere verbatim on disk (a capture group pulled out of a filename, or a
grouping string assembled from several captures), so they always carry a
``source_recipe_id``; without it the value cannot be re-derived and the
provenance claim is unverifiable. Every other source names a place a reader
can go look (the OME-XML block, the sidecar, the loader form), so no recipe
id applies."""

PIXEL_SIZE_SOURCE_VALUES: tuple[str, ...] = (
    "tiff_metadata_ome",
    "tiff_metadata_ome_pitch_corrected",
    "tiff_metadata_baseline",
    "imagej_metadata",
    "leica_xml",
    "keyence_xml",
    "annotation_yaml",
    "sample_metadata_yaml",
    "user_supplied",
    "user_supplied_folder",
)
"""The values of the :data:`PixelSizeSource` Literal as a runtime tuple, in
the same order.

The field-level validators and the io pixel-size readers check against
this one tuple rather than keeping their own copy of the allowed set; it
sits beside the Literal so an edit to one is made to the other."""


def validate_pixel_size_source(value: str | None) -> None:
    """Reject an out-of-vocabulary pixel-size source string.

    ``None`` is accepted (the no-value and conflict verdict paths carry
    no source). A non-``None`` value not in :data:`PIXEL_SIZE_SOURCE_VALUES`
    raises ``ValueError`` so a typo such as ``"ome_tiff"`` (for the real
    ``"tiff_metadata_ome"``) fails closed at the boundary instead of
    silently entering the registry's export projection.
    """

    if value is None:
        return
    if value not in PIXEL_SIZE_SOURCE_VALUES:
        raise ValueError(
            "pixel_size_um_source must be one of "
            f"{list(PIXEL_SIZE_SOURCE_VALUES)}, got {value!r}"
        )


AnnotationLayerStatus = Literal["complete", "incomplete", "not_applicable"]

PLACEHOLDER_PROVENANCE_VALUES: frozenset[str] = frozenset(
    {
        "unknown",
        "unk",
        "n/a",
        "na",
        "none",
        "null",
        "not applicable",
        "not_applicable",
        "not available",
        "not-available",
        "unavailable",
        "tbd",
    }
)
"""Single source for the null/unknown/N-A-shaped provenance stand-ins.

Every provenance-text validator across the contracts, training, and inference
layers rejects this vocabulary, either through
:func:`is_placeholder_provenance_text` (whole-string, case-insensitive, with
:data:`IDENTITY_STAND_INS` added) or, in the release-manifest recursive
check, by intersecting a value's tokens against this set less ``n/a`` to
catch a placeholder embedded in a longer string."""


IDENTITY_STAND_INS: frozenset[str] = frozenset(
    {"tba", "tbc", "todo", "fixme", "placeholder", "anonymous", "nobody"}
)
"""Whole words a person types in place of an identity or a value.

Checked only as a whole string, by :func:`is_placeholder_provenance_text`
and :func:`is_unacceptable_annotator_identity`; kept apart from
:data:`PLACEHOLDER_PROVENANCE_VALUES` because the release-manifest check
intersects a value's tokens against that set, and a profile id or a
path may legitimately contain one of these words."""


def is_placeholder_provenance_text(value: str | None) -> bool:
    """Return True when provenance text is a forbidden placeholder token.

    Token-only filter shared across every provenance string field
    (annotator, slide_id, microscope, cohort replicate/position/
    objective/etc.). The vocabulary covers null/unknown/N/A-shaped
    stand-ins regardless of case or surrounding whitespace. Returns
    False for ``None`` and for valid short identifiers a wet-lab
    convention might legitimately produce (replicate "1", position
    "A"); callers that need the stricter annotator-identity gate, which
    rejects any single character, reach for
    ``is_unacceptable_annotator_identity`` instead.
    """

    if value is None:
        return False
    text = value.strip()
    if not text:
        return False
    return text.casefold() in PLACEHOLDER_PROVENANCE_VALUES | IDENTITY_STAND_INS


def is_iso_calendar_date(value: str | None) -> bool:
    """Return True when value is a calendar date in ISO-8601 ``YYYY-MM-DD``.

    The sample-package schema records ``acquisition_date`` as a calendar-date
    ordering key, so a full timestamp (``2016-10-12T16:53:51``), a slash form
    (``2016/10/12``), or freeform text (``yesterday``) is rejected: each would
    misorder samples on a lexicographic sort. The package write validator and
    the finalize gate share this one predicate so they cannot diverge on what
    a date is. ``None`` and empty text return False; the caller decides
    whether absence is allowed.
    """
    from datetime import date

    if value is None:
        return False
    text = value.strip()
    if not text:
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def named_source_lab(value: str | None) -> str | None:
    """The lab a person named as a package's sender, stripped, or ``None`` when none was named.

    Empty text, whitespace alone, and the placeholder vocabulary
    (``"unknown"``, ``"n/a"`` and similar) name no lab. The sample package
    refuses such a value in ``source_lab``; the export form and intake read
    them as a lab still to be named.
    """

    if value is None:
        return None
    text = value.strip()
    if not text or is_placeholder_provenance_text(text):
        return None
    return text


def source_lab_group(value: str) -> str:
    """The identity a sending lab is grouped by: its name casefolded, each run of whitespace one space.

    Labs type their own names, so ``Smith Lab`` and ``smith  lab`` name one lab.
    Holding out by lab compares these identities, so two spellings of one lab
    fall on one side of the split; the package keeps the name as written.
    """

    return " ".join(value.split()).casefold()


def is_unacceptable_annotator_identity(value: str | None) -> bool:
    """Return True when value is unusable as a human annotator identity.

    Stricter than :func:`is_placeholder_provenance_text` along one axis: it
    requires at least two non-whitespace characters, so a single typed letter
    and whitespace alone both fail, while the two-letter initials that lab
    annotators conventionally use pass. The placeholder token vocabulary
    (``"unknown"``, ``"null"``, ``"n/a"``, ``"not_applicable"`` and similar)
    stays rejected.

    Returns False for ``None``, the canonical "no claim of identity" shape, so
    a caller can write ``if value is None or
    is_unacceptable_annotator_identity(value)`` and decide separately what
    absence means.
    """

    if value is None:
        return False
    text = value.strip()
    if len(text) < 2:
        return True
    return text.casefold() in PLACEHOLDER_PROVENANCE_VALUES | IDENTITY_STAND_INS
