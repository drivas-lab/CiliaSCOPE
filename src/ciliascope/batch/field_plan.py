"""Turn delivered folders into the per-field jobs a batch run executes.

A delivery arrives as one folder per condition. A field may store each
channel in its own TIFF or keep all channels inside one TIFF. Planning is
separated from running so that every refusal a folder can earn (an
ambiguous channel convention, a missing required channel, an image with no
pixel-size metadata) is raised before the first model is loaded, not on
one field hours into a run.

Notes
-----
Separate-channel planning reads filenames, TIFF metadata, and a Leica
acquisition sidecar where the delivery has one. Packed planning also
resolves each field's physical source-plane count and calibration. Folder
bindings name those physical planes directly, so a blank biological
channel remains a valid model input and can never shift another channel's
choice.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.knowledge.channels.input_bindings import (
    CILIUM_MODEL_BINDING,
    NAME_THE_CILIUM_CHANNEL,
    CiliumModelChannelReason,
    cilium_channel_name_kept,
    is_cilium_stain,
)
from ciliascope.knowledge.channels.input_bindings import (
    cilium_model_channel as settle_cilium_model_channel,
)
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.image_pixel_size import (
    ImagePixelSize,
    image_pixel_size,
    pixel_size_unavailable,
)
from ciliascope.io.calibration.pixel_size_agreement import channel_without_usable_pixel_size
from ciliascope.io.calibration.pixel_size_file_reads import (
    PixelSizeFileReads,
    file_reads_or_new,
)
from ciliascope.io.calibration.pixel_size_calibration import PixelSizeProbeResult
from ciliascope.io.calibration.pixel_size_calibration import (
    IMAGE_STATED_PIXEL_SIZE_SOURCES,
    UnreadableImageFile,
    recorded_pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_value_text,
)
from ciliascope.io.calibration.pixel_size_probes import (
    ChosenPixelSize,
    FolderChosenSources,
    FolderPixelSize,
    KeptPixelSize,
    PixelSizeDecisions,
    PixelSizeStatedByChannel,
    channels_disagree_sentence,
    out_of_range_pixel_size_note,
    package_pixel_size_decision,
    pixel_size_decision_key,
    pixel_size_stated_by_channel,
    reader_reason,
)
from ciliascope.io.field_settings import FieldSettings, read_field_settings
from ciliascope.io.folder_channel_stains import (
    FOLDER_CHANNEL_STAIN_SOURCE,
    FolderChannelStains,
    channel_layout,
    folder_channel_stains_for,
    folder_channel_stains_scope,
    read_folder_channel_stains,
    read_folder_channel_stains_marker_entries,
)
from ciliascope.io.folder_pixel_size import read_folder_chosen_sources, read_folder_pixel_size
from ciliascope.io.folder_run_layout import (
    FIELDS_DIRNAME,
    PACKAGE_DIRNAME,
    read_field_record,
    NamedForTheImage,
)
from ciliascope.io.package.reader import (
    read_package_channel_declaration,
    read_package_marker_entries,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.io.source.channel_conventions import (
    MANUAL_ASSIGNMENT_CONVENTION_NAME,
    ChannelConvention,
    builtin_conventions,
    convention_label,
    convention_marker_source,
    read_convention_stains,
)
from ciliascope.io.source.convention_detection import read_folder_conventions
from ciliascope.io.source.folder_survey import (
    OME_MULTICHANNELS,
    PACKED_CHANNELS,
    FolderSurvey,
    files_uniformly_resolve_to,
    survey_folder,
    survey_ome_folder,
    survey_packed_folder,
)
from ciliascope.io.source.image_planes import (
    ImagePlaneSource,
    read_packed_channel_first,
    packed_channel_layout,
    squeeze_series_layout,
    _require_two_dimensional_planes,
)
from ciliascope.io.calibration.leica_metadata import (
    LeicaSidecarMalformed,
    leica_acquisition_metadata,
)
from ciliascope.io.source.loaders import (
    GenericOmeTiffLoader,
    ome_plane_stains,
    ome_tiff_plane_count,
    ome_tiff_planes,
)
from ciliascope.io.source.stain_corrections import (
    StainCorrections,
    corrected_file_stains,
    names_a_stain,
)
from ciliascope.knowledge import load_channel_conventions
from ciliascope.knowledge.declared_markers import (
    CarriedMarkerDefinitionRefused,
    declared_markers_of,
    local_declared_markers,
)
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibrary,
    MarkerLibraryEntry,
    load_marker_library,
    resolve_marker_id,
)

_TIFF_SUFFIXES = frozenset({".tif", ".tiff"})

SAMPLE_ID_RECIPE_ID = "folder-name-and-convention-fov-prefix-v1"
"""Names the rule that composes a batch-run field's sample id.

The id is the source folder's name, two underscores, and the
field-of-view prefix the channel convention splits off the channel
filenames. Recording which rule produced an identity is what lets a
reader of the package tell a derived id from one a person typed, and
tell this rule from a different one applied to the same delivery.

Versioned because the composed string is what every measured row is
keyed on: changing how the id is built changes what two tables can be
joined on, so a change here takes a new id rather than silently
redefining this one.
"""

SAMPLE_ID_SOURCE = "filename_regex"
"""The metadata source a planned field's sample id records.

The filename is the discriminating part of the composed id, since it is
what separates one field from the next, so that is the source named; the
folder name qualifies it so two conditions' ``Pos001`` stay distinct.
Every package written into a planned field's slot, by a folder run or
by a hand correction saved into the same slot, records this source with
:data:`SAMPLE_ID_RECIPE_ID`.
"""

NUCLEUS_MARKER_CATEGORY = "nucleus"
"""Marker-library category whose channel feeds the cascade's nucleus input."""

CILIUM_MARKER_CATEGORY = "cilium-body"
"""Marker-library category whose channel feeds the cascade's cilium input."""


@dataclass(frozen=True)
class FieldChannel:
    """One channel of a field's image, with the stain a run plans for it.

    A channel without a stain is still part of the image, so the field's
    package holds it, declared ``unknown-stain``.

    Attributes
    ----------
    source : ImagePlaneSource
        The plane the channel is read from.
    marker_id : str | None
        The stain the plan declares on the channel, or ``None`` for a channel
        that carries none: one declared not measured, or one nothing names.
    marker_id_source : str
        How the channel's stain, or the absence of one, was determined.
    """

    source: ImagePlaneSource
    marker_id: str | None
    marker_id_source: str


@dataclass(frozen=True)
class FieldJob:
    """One field with explicit calibration (µm/px) and unique channel planes in file
    order. Keep unmodelled channels for subsequent measurements.
    """

    sample_id: str
    source_folder: Path
    field_prefix: str
    nucleus_image_source: ImagePlaneSource
    cilium_image_source: ImagePlaneSource
    nucleus_marker_id: str
    cilium_marker_id: str
    pixel_size_um: float
    pixel_size_source: str
    image_channels: tuple[FieldChannel, ...]
    nucleus_marker_id_source: str = "inferred"
    pixel_size_cross_checked_sources: tuple[str, ...] = ()
    """The other sources that state a pixel size for the field and were
    compared with the one used (a ``sample_metadata.yaml`` beside an image
    whose own metadata prevails, for one). The field's package records them
    with the value, as a package saved from the plugin does."""
    pixel_size_cross_check_drift_warning_um_per_px: float | None = None
    """How far those sources lie from the value used, when it is more than
    their rounding explains; ``None`` when they agree."""
    pixel_size_cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    """The value each of those sources states, keyed by source."""
    pixel_size_stated_by_channel: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    """What each channel file of the field states, by the channel's position,
    when the channel files do not state one pixel size; empty when they do.
    The field's package records it as ``pixel_size_um_stated_by_channel``."""
    cilium_marker_id_source: str = "inferred"
    source_plane_count: int | None = None
    overlay_derived: bool = False
    signal_image_sources: tuple[tuple[str, ImagePlaneSource], ...] = ()
    """Cilium-localized markers beyond the segmentation channel, as
    ``(marker_id, plane)`` pairs sorted by marker id. Each is profiled along
    every cilium centerline at Measure; none is a model input."""
    signal_marker_id_sources: tuple[str, ...] = ()
    """How the stain of each plane of ``signal_image_sources`` was determined,
    in the same order. Every channel carries its own source, as the nucleus
    and the cilium channel do: a signal plane a person named is
    ``user_confirmed`` beside a cilium plane read from its file name
    (``inferred``). A job is refused unless it gives one source per signal
    plane."""
    cilium_model_channel_named: bool = False
    """Whether a person named the cilium plane as the one the cilium model
    reads, in which case the field's package records which of its channels
    was named, so it is measured on that channel without the folder's
    records. ``False`` when the field's stains settled it by themselves: the
    plane carries ARL13B, the stain the model was trained on, or is the
    field's only cilium stain."""
    named_for_the_image: NamedForTheImage = field(default_factory=NamedForTheImage)
    """The channel decisions made for this image alone, kept in its field
    record once it has a package so a later run plans it the same way."""
    basal_body_suggestion_disabled: bool = False
    """Whether a person opted the image out of basal-body suggestions (in
    its record of settings, or in the package it already has); its package
    keeps the choice."""
    microscope: MetadataSlot | None = None
    objective: MetadataSlot | None = None
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    """The definition of each marker the job names that the built-in library
    lacks, from the planning machine's marker library and the definitions the
    run folder's records of the field carry. The field's package carries
    them (:mod:`ciliascope.knowledge.declared_markers`)."""

    def __post_init__(self) -> None:
        if len(self.signal_marker_id_sources) != len(self.signal_image_sources):
            raise ValueError(
                f"field {self.sample_id!r} has {len(self.signal_image_sources)} signal "
                f"planes and {len(self.signal_marker_id_sources)} stain sources for "
                "them; each signal plane carries the source of its own stain"
            )
        sources = [channel.source for channel in self.image_channels]
        if len(set(sources)) != len(sources):
            raise ValueError(
                f"field {self.sample_id!r} lists one image plane as more than one channel"
            )
        stains = {channel.source: channel.marker_id for channel in self.image_channels}
        read = (
            ("nucleus", self.nucleus_image_source, self.nucleus_marker_id),
            ("cilium", self.cilium_image_source, self.cilium_marker_id),
            *(("signal", source, marker_id) for marker_id, source in self.signal_image_sources),
        )
        for role, source, marker_id in read:
            if source not in stains or stains[source] != marker_id:
                raise ValueError(
                    f"field {self.sample_id!r} reads its {role} plane {source} as "
                    f"{marker_id}, which is not one of the image's channels with that stain"
                )

    def channel_index_of(self, source: ImagePlaneSource) -> int:
        """The position of the channel read from ``source`` in the image and its package."""

        return [channel.source for channel in self.image_channels].index(source)

    @property
    def nucleus_image_path(self) -> Path:
        """Physical TIFF path retained for records and source fingerprints."""

        return self.nucleus_image_source.path

    @property
    def cilium_image_path(self) -> Path:
        """Physical TIFF path retained for records and source fingerprints."""

        return self.cilium_image_source.path


@dataclass(frozen=True)
class FieldCalibrationConflict:
    """Record of a field excluded from a run because its pixel-size sources disagree
    beyond rounding.

    Carries each disagreeing source and value in µm/px, an optional suggested_source
    when one source outranks the others, and a message explaining how to resolve the
    conflict before measuring.
    """

    field_prefix: str
    suggested_source: str | None
    pixel_sizes_um: tuple[tuple[str, float], ...]
    message: str

    def as_record(self) -> dict[str, object]:
        """The conflict as a run record and ``batch plan`` list it, with its sentence."""

        return {
            "field": self.field_prefix,
            "suggested_source": self.suggested_source,
            "pixel_sizes_um": [
                {"source": source, "pixel_size_um": value}
                for source, value in self.pixel_sizes_um
            ],
            "message": self.message,
        }


@dataclass(frozen=True)
class FolderPlan:
    """Every field becomes a job or carries an exclusion. Separate unreadable images
    from missing or conflicting calibration because a manual pixel size can only
    address calibration.
    """

    folder: Path
    convention: ChannelConvention
    jobs: tuple[FieldJob, ...]
    skipped: tuple[Path, ...]
    incomplete: tuple[str, ...]
    incomplete_reasons: tuple[tuple[str, str], ...] = ()
    uncalibrated: tuple[str, ...] = ()
    pixel_size_reports: tuple[str, ...] = ()
    calibration_conflicts: tuple[FieldCalibrationConflict, ...] = ()
    on_another_cilium_stain: tuple[ImageOnAnotherCiliumStain, ...] = ()
    unreadable: tuple[tuple[str, str], ...] = ()


def _field_stains(
    convention: ChannelConvention, paths: Sequence[Path]
) -> tuple[tuple[str | None, ...], tuple[str, ...]]:
    """The stains a filename convention reads from a field's file names, and the source of each.

    A person-written convention's stains are the person's
    (``user_confirmed``); a built-in convention's are ``inferred``.
    A channel file the built-in layout has no stain rule for leaves that
    image's positional measurement stains unnamed.
    """

    read = read_convention_stains(convention, tuple(path.name for path in paths))
    return read, (convention_marker_source(convention),) * len(read)


@dataclass(frozen=True)
class _OmeFileStains:
    """What one OME-TIFF and its folder's plane declaration give its planes, by plane.

    ``marker_ids`` holds ``None`` for a plane neither names, and ``sources``
    the source of each stain: ``inferred`` for one the file's own channel
    name names, ``cohort_manifest`` for one the folder's plane declaration
    gives. ``every_name_names_a_stain`` says whether the file's channel
    names alone name a stain for every plane.
    """

    marker_ids: tuple[str | None, ...]
    sources: tuple[str, ...]
    every_name_names_a_stain: bool


def _ome_file_stains(
    image_path: Path, plane_bindings: Mapping[int, str], file_reads: PixelSizeFileReads | None = None
) -> _OmeFileStains:
    """Read OME stains in display order, splitting RGB samples. Channel names take
    precedence over folder plane bindings. Reject Z and time axes.
    """

    file_reads = file_reads_or_new(file_reads)
    planes = ome_tiff_planes(image_path, file_reads=file_reads)
    if planes.not_channels is not None:
        raise InputRefusal(planes.not_channels)
    library = local_declared_markers().library
    file_marker_ids = tuple(
        None if marker == UNKNOWN_STAIN_MARKER_ID else marker
        for marker in (
            resolve_marker_id(name, library) if isinstance(name, str) else None
            for name in planes.names
        )
    )
    stains = ome_plane_stains(file_marker_ids, plane_bindings)
    return _OmeFileStains(
        marker_ids=stains.marker_ids,
        sources=tuple(
            FOLDER_CHANNEL_STAIN_SOURCE if bound and marker_id else "inferred"
            for bound, marker_id in zip(stains.from_binding, stains.marker_ids, strict=True)
        ),
        every_name_names_a_stain=all(file_marker_ids),
    )


def _stains_named_for_the_run(
    convention: ChannelConvention,
    paths: Sequence[Path],
    corrections: StainCorrections,
) -> dict[int, str]:
    """The stain the run's corrections name for each channel of a field they cover, by position.

    A channel is covered when the stain a built-in convention reads from
    its file name is one the corrections map
    (:func:`~ciliascope.io.source.stain_corrections.corrected_file_stains`).
    Empty for a person-written convention, whose stains are not corrected
    for a run.
    """

    if not convention.builtin or not corrections:
        return {}
    read = read_convention_stains(convention, tuple(path.name for path in paths))
    stains, sources = corrected_file_stains(read, corrections)
    return {
        index: marker_id
        for index, (marker_id, source) in enumerate(zip(stains, sources, strict=True))
        if source == "user_confirmed" and marker_id is not None
    }


def folder_tiffs(folder: Path) -> list[Path]:
    """Return sorted ``.tif``/``.tiff`` files directly in ``folder`` without recursing
    into vendor subdirectories such as Leica ``overlay/``.
    """

    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in _TIFF_SUFFIXES
    )


def channel_convention_record(convention: ChannelConvention) -> dict[str, object]:
    """Serialize ``convention`` for a run record with ``channel_convention`` and
    ``channel_convention_origin`` (``knowledge_pack``, ``user_defined``, or
    ``manual_assignment``).

    Includes ``channel_convention_definition``
    (:meth:`ciliascope.knowledge.types.ChannelConvention.to_dict`) whenever the
    origin is not ``knowledge_pack`` so the record remains self-describing.
    """

    record: dict[str, object] = {"channel_convention": convention.name}
    if convention.name == MANUAL_ASSIGNMENT_CONVENTION_NAME:
        origin = "manual_assignment"
    elif convention in (OME_MULTICHANNELS, PACKED_CHANNELS, *builtin_conventions()):
        origin = "knowledge_pack"
    else:
        origin = "user_defined"
    record["channel_convention_origin"] = origin
    if origin != "knowledge_pack":
        record["channel_convention_definition"] = convention.to_dict()
    return record


def resolve_convention(
    folder: Path,
    tiffs: Sequence[Path],
    *,
    convention_name: str | None,
) -> ChannelConvention:
    """Use the named convention without redetection, or require one unambiguous
    interpretation covering the entire folder.
    """

    if convention_name is not None:
        from ciliascope.preferences.active_conventions import (
            active_channel_convention_named,
        )

        return active_channel_convention_named(convention_name)

    conventions = load_channel_conventions()
    matches = tuple(
        reading.convention
        for reading in read_folder_conventions(tiffs, conventions).whole
    )
    if not matches:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                f"no registered channel convention classifies every "
                f"channel file in {folder}; name one explicitly or "
                "register a convention that reads this layout"
            ),
            context={
                "folder": str(folder),
                "file_count": len(tiffs),
                "registered_conventions": sorted(c.name for c in conventions),
            },
        )
    if len(matches) > 1:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=(
                f"{len(matches)} channel naming conventions read the file "
                f"names in {folder} ("
                + ", ".join(f"{convention_label(c)} [{c.name}]" for c in matches)
                + "), and they would group its channels differently; choose "
                "the one these images were acquired under as the Convention "
                "in the Channels block of Load images, or give its name in "
                "brackets with --convention on the command line"
            ),
            context={
                "folder": str(folder),
                "candidates": sorted(c.name for c in matches),
            },
        )
    return matches[0]


def _category_of(marker_id: str, library: MarkerLibrary) -> str | None:
    entry = library.get(marker_id)
    return None if entry is None else entry.category


def _declared_channels(marker_ids: Mapping[int, str | None]) -> SampleChannels:
    """The declared stains of a field's channels, by channel index, as a channel record."""

    return SampleChannels(
        assignments=tuple(
            ChannelAssignment(
                index=index, marker_id=marker_id, marker_id_source=None, display_name=marker_id
            )
            for index, marker_id in sorted(marker_ids.items())
            if marker_id
        )
    )


def packed_channel_binding_issue(
    bindings: Mapping[int, str],
    *,
    marker_library: MarkerLibrary | None = None,
    cilium_model_channel: int | None = None,
) -> str | None:
    """Return a Load images instruction when bindings fail to identify one nucleus and
    one cilium input. Duplicate markers are invalid. Multiple cilium stains need a
    named plane or ARL13B.
    """

    library = marker_library if marker_library is not None else load_marker_library()
    categories = [
        _category_of(marker_id, library) for marker_id in bindings.values()
    ]
    nucleus_count = categories.count(NUCLEUS_MARKER_CATEGORY)
    cilium_count = sum(is_cilium_stain(marker_id, library) for marker_id in bindings.values())
    if nucleus_count == 0 and cilium_count == 0:
        return "Choose which channel shows nuclei and which shows cilia on the Load images tab."
    if nucleus_count == 0:
        return "Choose which channel shows nuclei on the Load images tab."
    if cilium_count == 0:
        return "Choose which channel shows cilia on the Load images tab."
    if nucleus_count > 1:
        return "Choose one nucleus channel for Find objects on the Load images tab."
    declared = [marker for marker in bindings.values() if library.get(marker) is not None]
    if len(declared) != len(set(declared)):
        return "Choose each marker for one channel only on the Load images tab."
    channels = _declared_channels(bindings)
    try:
        resolved = settle_cilium_model_channel(
            channels, library, named_channel_index=cilium_model_channel
        )
    except ValueError:
        carried = bindings.get(cilium_model_channel) if cilium_model_channel is not None else None
        stain = f"carries {carried}, which" if carried else "carries no marker, so it"
        return (
            f"Channel {cilium_model_channel} is set to Role Cilium but {stain} does not "
            f"show cilia; {NAME_THE_CILIUM_CHANNEL}."
        )
    if resolved.reason == "several_cilium_stains":
        return (
            "These images carry several cilium stains "
            f"({', '.join(_cilium_stains_of(channels, library))}) and none is ARL13B; "
            f"{NAME_THE_CILIUM_CHANNEL}."
        )
    return None


def _cilium_stains_of(channels: SampleChannels, library: MarkerLibrary) -> list[str]:
    """The cilium stains ``channels`` carry, in channel order."""

    return [
        assignment.marker_id
        for assignment in sorted(channels, key=lambda a: a.index)
        if is_cilium_stain(assignment.marker_id, library)
    ]


def _listed(items: Sequence[str]) -> str:
    """``items`` as words: ``a``, ``a and b``, ``a, b and c``."""

    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _plane_labels(plane_names: Sequence[str | None]) -> tuple[str, ...]:
    """What to call each plane of a one-file field in a sentence.

    The position counted from zero, as the Load images tab titles the
    channel, with the name the file states for it when it states one.
    """

    return tuple(
        f"channel {index} ({name.strip()})" if name and name.strip() else f"channel {index}"
        for index, name in enumerate(plane_names)
    )


def _missing_channel_reason(
    channel_labels: Sequence[str],
    marker_ids: Sequence[str | None],
    *,
    lacks_nucleus: bool,
    lacks_cilium: bool,
) -> str:
    """Why a field with no nucleus channel or no cilium channel is left out, in one sentence.

    Says what no channel shows and names the channels that carry no stain:
    the missing stain is named on one of those, or the channel was not
    imaged at all when there is none.
    """

    shown = " or ".join(
        word
        for word, lacking in (("nuclei", lacks_nucleus), ("cilia", lacks_cilium))
        if lacking
    )
    unstained = [
        label
        for label, marker_id in zip(channel_labels, marker_ids, strict=True)
        if not names_a_stain(marker_id)
    ]
    if not unstained:
        return f"No channel shows {shown}."
    verb = "has" if len(unstained) == 1 else "have"
    return f"No channel shows {shown}; {_listed(unstained)} {verb} no stain."


def _source_for_category(
    *,
    sources: Sequence[ImagePlaneSource],
    marker_ids: Sequence[str | None],
    category: str,
    library: MarkerLibrary,
    field_prefix: str,
) -> tuple[ImagePlaneSource, str] | None:
    """Return the one declared image plane carrying ``category``.

    No match makes the field incomplete. More than one match is a refusal:
    choosing between two biologically valid inputs belongs to the scientist,
    not to registration order.
    """

    hits = [
        (source, marker_id)
        for source, marker_id in zip(sources, marker_ids)
        if marker_id is not None
        and _category_of(marker_id, library) == category
    ]
    if not hits:
        return None
    if len(hits) > 1:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=(
                f"field {field_prefix!r} carries {len(hits)} channels of "
                f"category {category!r} "
                f"({', '.join(sorted(marker for _, marker in hits))}); "
                "name the marker this run should measure rather than "
                "letting the engine pick one"
            ),
            context={
                "field_prefix": field_prefix,
                "category": category,
                "markers": sorted(marker for _, marker in hits),
            },
        )
    return hits[0]


def _cilium_sources(
    *,
    sources: Sequence[ImagePlaneSource],
    marker_ids: Sequence[str | None],
    library: MarkerLibrary,
    field_prefix: str,
    named_index: int | None = None,
) -> tuple[
    tuple[ImagePlaneSource, str] | None,
    tuple[tuple[str, ImagePlaneSource], ...],
    CiliumModelChannelReason,
]:
    """Split the field's cilium-stain planes into the segmentation plane and signals.

    The planes are the ones :func:`cilium_model_and_signal_positions`
    settles, at those positions of ``sources``. Returns the segmentation
    plane with its marker (``None`` for a field without a cilium stain,
    which is incomplete), the signals sorted by marker with their planes,
    and how the plane was settled.
    """

    read, signals, reason = cilium_model_and_signal_positions(
        marker_ids, library=library, field_prefix=field_prefix, named_index=named_index
    )
    if read is None:
        return None, (), reason
    return (
        (sources[read], str(marker_ids[read])),
        tuple((str(marker_ids[index]), sources[index]) for index in signals),
        reason,
    )


def cilium_model_and_signal_positions(
    marker_ids: Sequence[str | None],
    *,
    library: MarkerLibrary,
    field_prefix: str,
    named_index: int | None = None,
) -> tuple[int | None, tuple[int, ...], CiliumModelChannelReason]:
    """Return the segmentation index, marker-sorted signal indices and any absence
    reason. Prefer a named channel, then ARL13B, then a sole cilium stain. Refuse
    duplicate or ambiguous markers.
    """

    hits = [
        (index, marker_id)
        for index, marker_id in enumerate(marker_ids)
        if is_cilium_stain(marker_id, library)
    ]
    hit_markers = sorted(str(marker) for _index, marker in hits)
    if len(set(hit_markers)) != len(hit_markers):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=(
                f"field {field_prefix!r} declares one cilium marker on more than one "
                f"channel ({', '.join(hit_markers)}); a marker names one channel"
            ),
            context={
                "field_prefix": field_prefix,
                "category": CILIUM_MARKER_CATEGORY,
                "markers": hit_markers,
            },
        )
    channels = _declared_channels(dict(enumerate(marker_ids)))
    try:
        resolved = settle_cilium_model_channel(channels, library, named_channel_index=named_index)
    except ValueError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=f"field {field_prefix!r}: {err}; {NAME_THE_CILIUM_CHANNEL}",
            context={
                "field_prefix": field_prefix,
                "named_channel": named_index,
                "markers": hit_markers,
            },
        ) from err
    if resolved.assignment is None:
        if resolved.reason == "no_cilium_stain":
            return None, (), resolved.reason
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=(
                f"field {field_prefix!r} carries {len(hits)} cilium stains "
                f"({', '.join(hit_markers)}) and none is "
                f"{CILIUM_MODEL_BINDING.required_marker_id!r}, the stain the cilium model "
                f"was trained on; {NAME_THE_CILIUM_CHANNEL}"
            ),
            context={
                "field_prefix": field_prefix,
                "category": CILIUM_MARKER_CATEGORY,
                "markers": hit_markers,
            },
        )
    read = resolved.assignment.index
    signals = tuple(
        index
        for index, _marker in sorted(
            ((index, marker) for index, marker in hits if index != read),
            key=lambda item: str(item[1]),
        )
    )
    return read, signals, resolved.reason


class _UnreadableFieldFile(Exception):
    """A channel file of a field that cannot be opened as an image at all.

    ``sentence`` names the file and says why, in the reader's words (``is
    not a TIFF file``, ``does not exist``). Such a field is left out as
    unreadable, not as one without a pixel size: a pixel size entered for
    it would not make it measurable.
    """

    def __init__(self, sentence: str) -> None:
        super().__init__(sentence)
        self.sentence = sentence


def _unavailable_or_unreadable(
    paths: Sequence[Path],
    err: Exception,
    file_reads: PixelSizeFileReads | None,
) -> Exception:
    """The refusal for a field whose pixel-size metadata cannot be read.

    Worded as the Load images tab words it
    (:func:`~ciliascope.io.calibration.image_pixel_size.pixel_size_unavailable`);
    a field with a channel file that cannot be opened as an image at all is
    left out as unreadable instead.
    """

    try:
        return pixel_size_unavailable(paths, err, file_reads=file_reads)
    except UnreadableImageFile as unreadable:
        return _UnreadableFieldFile(_sentence(f"{unreadable.path.name} {unreadable.reason}"))


@dataclass(frozen=True)
class _FieldPixelSize:
    """A field's pixel size as the resolver settled it.

    The value and the source that supplied it, the sources it was compared
    with and how far they lay from it when that exceeded their rounding
    (both go into the field's package), what each channel file states when
    the channel files do not state one pixel size (into the package too),
    and the resolver's reports for the plan.
    """

    um: float
    source: str
    reports: tuple[str, ...]
    cross_checked_sources: tuple[str, ...]
    cross_check_drift_warning_um_per_px: float | None
    cross_checked_stated_um_per_px: Mapping[str, float]
    stated_by_channel: PixelSizeStatedByChannel = field(default_factory=dict)

    @classmethod
    def from_kept(cls, kept: KeptPixelSize, path: Path) -> _FieldPixelSize:
        """Build a ``user_supplied`` pixel size from a hand-entered ``kept`` decision
        and its cross-checked sources.

        Raises ``CiliaScopeError`` (``PIXEL_SIZE_UNAVAILABLE``), naming ``path``, if
        the value lies outside the accepted range.
        """

        refused = recorded_pixel_size_outside_accepted_range(
            float(kept.pixel_size_um), "user_supplied"
        )
        if refused is not None:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                message=(
                    f"{path.name} carries no usable pixel size: {refused}. Enter "
                    "the pixel size for this image in the plugin's Load images tab."
                ),
                context={
                    "image": str(path),
                    "out_of_range_pixel_size_um": float(kept.pixel_size_um),
                    "out_of_range_pixel_size_source": "user_supplied",
                },
            )
        return cls(
            um=float(kept.pixel_size_um),
            source="user_supplied",
            reports=(),
            cross_checked_sources=tuple(kept.cross_checked_sources),
            cross_check_drift_warning_um_per_px=kept.drift_um_per_px,
            cross_checked_stated_um_per_px=dict(kept.stated_um_per_px),
        )

    @classmethod
    def from_settled(cls, settled: ImagePixelSize, path: Path) -> _FieldPixelSize:
        """Keep the settled calibration, source and per-channel statements. Validate
        manual values before planning.
        """

        if settled.kept is not None:
            return replace(
                cls.from_kept(settled.kept, path),
                stated_by_channel=dict(settled.stated_by_channel),
            )
        assert settled.pixel_size_um is not None and settled.source is not None
        return cls(
            um=float(settled.pixel_size_um),
            source=str(settled.source),
            reports=settled.reports,
            cross_checked_sources=settled.cross_checked_sources,
            cross_check_drift_warning_um_per_px=settled.drift_um_per_px,
            cross_checked_stated_um_per_px=settled.cross_checked_stated_um_per_px,
            stated_by_channel=dict(settled.stated_by_channel),
        )


def _pixel_size_for(
    paths: Sequence[Path],
    convention: ChannelConvention,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    file_reads: PixelSizeFileReads | None = None,
    folder_chosen_sources: FolderChosenSources | None = None,
) -> _FieldPixelSize:
    """Resolve field calibration in µm/px with source and cross-checks. Distinguish
    unreadable files, unusable calibration and unresolved conflicts between sources.
    """

    reads = file_reads_or_new(file_reads)
    path = paths[0]
    names = ", ".join(channel.name for channel in paths)

    try:
        settled = image_pixel_size(
            paths,
            pixel_size_decisions,
            folder_chosen_sources=folder_chosen_sources,
            channel_conventions=(convention,),
            file_reads=reads,
        )
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
        raise _unavailable_or_unreadable(paths, err, reads) from err
    if settled.settled_by is not None:
        return _FieldPixelSize.from_settled(settled, path)
    disagreement = settled.channels_disagreement
    if disagreement is not None:
        raise _channels_disagree(
            paths, reads, _channels_disagree_fallback(paths, names, disagreement, reads)
        ) from disagreement
    if settled.conflict is not None:
        raise settled.conflict
    result = settled.result
    if result is not None and result.out_of_range is not None:
        raise _stated_out_of_range(path, result)
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
        message=(
            f"{path.name} carries no recognizable pixel-size metadata, "
            "and every measured length would be in the wrong units "
            "without it, so the run refuses rather than assuming a "
            f"value.{'' if result is None else _problem_sentences(result)}"
        ),
        context={"image": str(path)},
    )


def _channels_disagree_fallback(
    paths: Sequence[Path],
    names: str,
    disagreement: Exception,
    file_reads: PixelSizeFileReads,
) -> str:
    """Why a field's channel files give no one pixel size, when what each states cannot be named.

    Channel files whose tags state different values say so in the
    resolver's words; channel files of which only some state a usable
    value in their tags name those that do not.
    """

    if isinstance(disagreement, CiliaScopeError):
        return f"{_clause(disagreement.message)}, so the field has no pixel size"
    untagged: list[Path] = []
    for channel in paths:
        try:
            probe = file_reads.reading(channel).tiff_probe()
        except ValueError:
            probe = None
        if probe is None:
            untagged.append(channel)
    if untagged and len(untagged) < len(paths):
        stated = "; ".join(channel_without_usable_pixel_size(c) for c in untagged)
        return (
            "Only some of the field's channel files state a usable pixel size "
            f"in their tags: {stated}"
        )
    return (
        f"The pixel-size metadata of the channel files {names} cannot "
        f"be read as one pixel size: {reader_reason(disagreement)}"
    )


def _stated_by_channel_if_readable(
    paths: Sequence[Path], file_reads: PixelSizeFileReads
) -> dict[int, dict[str, float]]:
    """What each channel file states, when they do not state one pixel size; empty when they do.

    Empty too when a file's metadata cannot be read: the field's record
    then says nothing of its channel files rather than part of it, and
    reading the files for its value is where the defect is reported.
    """

    try:
        return pixel_size_stated_by_channel(paths, file_reads=file_reads)
    except (CiliaScopeError, UnreadableImageFile, ValueError, OSError):
        return {}


def _channels_disagree(
    paths: Sequence[Path], file_reads: PixelSizeFileReads, fallback: str
) -> CiliaScopeError:
    """The refusal of a field whose channel files do not state one pixel size.

    It names what each channel file states
    (:func:`~ciliascope.io.calibration.pixel_size_probes.channels_disagree_sentence`)
    and says how the field is given one: by a value entered for the image
    or for its folder. ``fallback`` is the sentence used when the files
    cannot be read again for what each states.
    """

    by_channel = _stated_by_channel_if_readable(paths, file_reads)
    message = (
        f"{channels_disagree_sentence(paths, by_channel)} The field has no pixel size "
        "until one is entered for the image or for its folder."
        if by_channel
        else _sentence(fallback)
    )
    context: dict[str, object] = {"image": str(paths[0])}
    if by_channel:
        context["pixel_size_um_stated_by_channel"] = by_channel
    return CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE, message=message, context=context
    )


def _sentence(text: str) -> str:
    """``text`` ending in exactly one full stop.

    A refusal of the plan is one sentence, often ending with a reader's or
    a library's own words (which may or may not end in a full stop); a
    report line built from it adds a clause only after taking the stop off.
    """

    return f"{text.rstrip().rstrip('.')}."


def _clause(text: str) -> str:
    """``text`` with its closing full stop taken off, to sit inside another sentence."""

    return text.rstrip().rstrip(".")


def _problem_sentences(result: PixelSizeProbeResult) -> str:
    """The resolver's reports of sources left out, as sentences to follow another.

    Empty when there are none; otherwise each report as its own sentence,
    each preceded by a space.
    """

    return "".join(f" {_sentence(problem)}" for problem in result.sidecar_problems)


def _stated_out_of_range(path: Path, result: PixelSizeProbeResult) -> CiliaScopeError:
    """The refusal for a field whose only stated pixel size lies outside the accepted range.

    ``result.out_of_range`` is that value, from whichever source stated it
    (OME block, resolution tags, ImageJ block, Keyence block, Leica
    sidecar, ``annotation.yaml`` or ``sample_metadata.yaml``); the message
    names the source and the value, and the context carries both.
    """

    assert result.out_of_range is not None
    return CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
        message=(
            f"{path.name} carries no usable pixel size: "
            f"{out_of_range_pixel_size_note(result)}. Enter the pixel size "
            "for this image in the plugin's Load images tab, or for a "
            "command-line run state it as pixel_size_um in a "
            "sample_metadata.yaml beside the images, if every image in the "
            "folder was taken at that pixel size."
            f"{_problem_sentences(result)}"
        ),
        context={
            "image": str(path),
            "out_of_range_pixel_size_um": float(result.out_of_range.pixel_size_um),
            "out_of_range_pixel_size_source": result.out_of_range.source,
        },
    )


def _one_file_field_pixel_size(
    path: Path,
    pixel_size_decisions: PixelSizeDecisions | None,
    file_reads: PixelSizeFileReads | None = None,
    folder_chosen_sources: FolderChosenSources | None = None,
) -> _FieldPixelSize:
    """Read µm/px and source evidence for a single file. Distinguish unreadable pixels
    from unavailable or conflicting calibration.
    """

    try:
        settled = image_pixel_size(
            (path,),
            pixel_size_decisions,
            folder_chosen_sources=folder_chosen_sources,
            file_reads=file_reads,
        )
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
        raise _unavailable_or_unreadable((path,), err, file_reads) from err
    if settled.settled_by is not None:
        return _FieldPixelSize.from_settled(settled, path)
    if settled.channels_disagreement is not None:
        raise pixel_size_unavailable((path,), settled.channels_disagreement) from (
            settled.channels_disagreement
        )
    if settled.conflict is not None:
        raise settled.conflict
    result = settled.result
    if result is not None and result.out_of_range is not None:
        raise _stated_out_of_range(path, result)
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
        message=(
            f"{path.name} carries no pixel-size metadata."
            f"{'' if result is None else _problem_sentences(result)}"
        ),
        context={"image": str(path)},
    )


def sample_id_for(
    folder: Path, field_prefix: str, *, root: Path | None = None
) -> str:
    """Combine the folder path relative to root with the cleaned field prefix. Omit
    empty or redundant prefixes. Including parent folders distinguishes replicate
    names across conditions.
    """

    cleaned = field_prefix.strip().strip("-_")
    group = folder.name
    if root is not None and folder != root:
        try:
            parts = folder.relative_to(root).parts
        except ValueError as err:
            # A field folder outside the root it was handed is a caller's
            # error; falling back to the folder name could merge two fields.
            raise ValueError(
                f"field folder {folder} is not located under cohort root "
                f"{root}; the identity cannot be made unique"
            ) from err
        if parts:
            group = "_".join(parts)
    if not cleaned or cleaned == folder.name.strip().strip("-_"):
        return group
    return f"{group}__{cleaned}"


def field_identities_or_raise(
    identified: Sequence[tuple[str, Path, str]],
) -> None:
    """Reject colliding sample IDs before two fields can share an output path. Joining
    path components and stripping punctuation can both collapse distinct names.
    """

    seen: dict[str, tuple[Path, str]] = {}
    for sample_id, source_folder, prefix in identified:
        prior = seen.get(sample_id)
        if prior is None:
            seen[sample_id] = (source_folder, prefix)
            continue
        prior_folder, prior_prefix = prior
        if prior_folder != source_folder:
            raise InputRefusal(
                f"two field folders resolve to the same identity "
                f"{sample_id!r}: {prior_folder} and {source_folder}; rename one so "
                "the folder keeps them distinct"
            )
        if prior_prefix != prefix:
            raise InputRefusal(
                f"two fields of {source_folder} resolve to the same identity "
                f"{sample_id!r}: {_named_prefix(prior_prefix)} and "
                f"{_named_prefix(prefix)}; rename the files of one so the "
                "folder keeps them distinct"
            )


def _named_prefix(prefix: str) -> str:
    return f"the files named {prefix!r}" if prefix.strip() else "the files with no prefix"


# The planner below, and its tests, call the private name; it is the same function.
_sample_id_for = sample_id_for


def read_folder_layout(
    folder_path: Path,
    tiffs: Sequence[Path],
    *,
    convention_name: str | None,
    given_convention: ChannelConvention | None,
    file_reads: PixelSizeFileReads | None = None,
) -> tuple[ChannelConvention, FolderSurvey]:
    """Group TIFFs into fields. Auto-select OME or packed channels only when every file
    matches. Otherwise use the supplied or detected naming convention.
    """

    from ciliascope.io.source.loaders import PackedChannelTiffLoader

    if convention_name == OME_MULTICHANNELS.name:
        return OME_MULTICHANNELS, survey_ome_folder(tiffs)
    if convention_name == PACKED_CHANNELS.name:
        return PACKED_CHANNELS, survey_packed_folder(tiffs)

    loader_ids: dict[Path, str | None] = {}
    ome = (
        convention_name in (None, OME_MULTICHANNELS.name)
        and files_uniformly_resolve_to(
            tiffs,
            GenericOmeTiffLoader.loader_id,
            memo=loader_ids,
            file_reads=file_reads,
        )
    )
    packed = (
        not ome
        and convention_name in (None, PACKED_CHANNELS.name)
        and files_uniformly_resolve_to(
            tiffs,
            PackedChannelTiffLoader.loader_id,
            memo=loader_ids,
            file_reads=file_reads,
        )
    )
    if ome:
        return OME_MULTICHANNELS, survey_ome_folder(tiffs)
    if packed:
        return PACKED_CHANNELS, survey_packed_folder(tiffs)
    if given_convention is not None:
        return given_convention, survey_folder(tiffs, given_convention)
    convention = resolve_convention(folder_path, tiffs, convention_name=convention_name)
    return convention, survey_folder(tiffs, convention)


def _planned_folder(
    folder: str | Path,
    *,
    convention_name: str | None = None,
    convention: ChannelConvention | None = None,
    marker_library: MarkerLibrary | None = None,
    cohort_root: str | Path | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    run_folder: str | Path | None = None,
    file_reads: PixelSizeFileReads | None = None,
    stain_corrections: StainCorrections | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> FolderPlan:
    """Resolve one source folder into per-field jobs, before the run holds them to one cilium stain.

    The arguments, behaviour and refusals are those :func:`plan_folder`
    documents. :func:`plan_folder` and :func:`plan_folders` call this for
    each folder and then leave out the images on another cilium stain and
    refuse a run whose other fields disagree
    (:func:`_held_to_one_cilium_stain`).
    """

    if convention is not None and convention_name is not None:
        raise ValueError(
            "give the channel convention by name or as itself, not both "
            f"({convention_name!r} and {convention.name!r})"
        )
    # The multichannel conventions are recognised by how the files resolve,
    # not by filename rules, so a given one is handled by its name.
    given_convention = convention
    if convention in (OME_MULTICHANNELS, PACKED_CHANNELS):
        convention_name = convention.name
        given_convention = None
    elif convention is not None:
        convention_name = convention.name

    folder_path = Path(folder)
    root_path = Path(cohort_root) if cohort_root is not None else None
    if not folder_path.is_dir():
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"source folder {folder_path} does not exist",
            context={"folder": str(folder_path)},
        )

    tiffs = folder_tiffs(folder_path)
    if not tiffs:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"source folder {folder_path} holds no TIFF files",
            context={"folder": str(folder_path)},
        )

    file_reads = file_reads_or_new(file_reads)
    convention, survey = read_folder_layout(
        folder_path,
        tiffs,
        convention_name=convention_name,
        given_convention=given_convention,
        file_reads=file_reads,
    )
    if not survey.fov_groups:
        # Only reachable when a convention was given, by name or as
        # itself: detection already requires that its candidate group the
        # folder into at least one field, and plan_folders leaves out a
        # folder of a tree that a given convention groups nothing from. The
        # convention given reads none of this folder, so the delivery was
        # acquired under another naming layout. An empty plan instead would
        # let a run write a record of zero fields measured for a folder
        # that holds many.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                f"channel convention {convention.name!r} groups none of "
                f"the {len(tiffs)} TIFFs in {folder_path} into a field of "
                "view; the folder was acquired under a different naming "
                "layout than the one named"
            ),
            context={
                "folder": str(folder_path),
                "channel_convention": convention.name,
                "file_count": len(tiffs),
            },
        )
    declared = (
        local_declared_markers()
        if marker_library is None
        else declared_markers_of(marker_library, scope="the marker library the folder is planned with")
    )
    jobs: list[FieldJob] = []
    incomplete: list[str] = []
    incomplete_reasons: list[tuple[str, str]] = []
    # What each multichannel image whose stains leave its nucleus or cilium
    # channel unsettled still needs a person to choose.
    unsettled_choices: list[str] = []
    channel_refusals: list[CiliaScopeError] = []
    uncalibrated: list[str] = []
    pixel_size_reports: list[str] = []
    calibration_conflicts: list[FieldCalibrationConflict] = []
    unreadable: list[tuple[str, str]] = []
    corrections = stain_corrections or {}
    try:
        folder_channel_assignments = (
            read_folder_channel_stains(run_folder) if run_folder is not None else ()
        )
        # The folder's channel stains are read with the definitions they
        # carry, so a lab's own marker named there means on this machine
        # what it meant where it was named.
        folder_declared = (
            declared.with_carried_entries(
                read_folder_channel_stains_marker_entries(run_folder),
                scope=folder_channel_stains_scope(run_folder),
            )
            if run_folder is not None
            else declared
        )
    except CarriedMarkerDefinitionRefused as err:
        raise _carried_markers_refused(folder_path, err) from err
    # The sources chosen for the folder's images where their pixel-size
    # sources conflict, in order, kept beside the folder's pixel size.
    folder_chosen_sources = (
        read_folder_chosen_sources(run_folder) if run_folder is not None else None
    )
    for group in survey.fov_groups:
        field_declared = declared
        recorded = _RecordedStains()
        marker_id_source = "inferred"
        channel_sources: tuple[str, ...] | None = None
        packed_colour_overlay = False
        # Resolve channel geometry before calibration, so a stack is refused
        # as a stack even when its pixel-size metadata is also damaged.
        try:
            if convention is PACKED_CHANNELS:
                image_path = group.paths[0]
                reading = file_reads.reading(image_path)
                raw_shape, raw_axes, _dtype = reading.series_layout()
                shape, axes = squeeze_series_layout(raw_shape, raw_axes)
                layout = packed_channel_layout(shape, axes, name=image_path.name)
                if layout.channel_axis is None:
                    raise InputRefusal(layout.refusal)
                _require_two_dimensional_planes(
                    image_path, shape[:layout.channel_axis] + shape[layout.channel_axis + 1:]
                )
                source_plane_count = shape[layout.channel_axis]
                packed_colour_overlay = (
                    axes[layout.channel_axis].upper() == "S" and reading.photometric_rgb()
                )
                bindings = dict(packed_channel_bindings or {})
                marker_ids = tuple(
                    bindings.get(source_index)
                    for source_index in range(source_plane_count)
                )
                recorded = _recorded_stains(
                    # Packed overlays may omit empty display planes. Their
                    # saved display positions cannot identify source planes
                    # from headers alone; visible choices arrive already
                    # mapped to source planes by the opened image.
                    None,
                    _sample_id_for(folder_path, group.prefix, root=root_path),
                    group.paths, convention, (),
                    channel_count=source_plane_count, file_reads=file_reads,
                    image_channel_decisions=image_channel_decisions,
                )
                field_declared = folder_declared.with_carried_entries(
                    recorded.marker_entries, scope=recorded.marker_entries_scope
                )
                marker_ids, channel_sources = channel_stains_in_order(
                    marker_ids, ("cohort_manifest",) * source_plane_count,
                    folder_markers=recorded.folder_markers,
                    folder_not_measured=recorded.folder_not_measured,
                    own_markers=recorded.own_markers,
                    own_not_measured=recorded.own_not_measured,
                )
                named_cilium_plane = (
                    packed_cilium_model_channel
                    if recorded.cilium_model_channel is None
                    else recorded.named_cilium_channel(marker_ids, field_declared.library)
                )
                binding_issue = packed_channel_binding_issue(
                    {index: marker for index, marker in enumerate(marker_ids) if marker},
                    marker_library=field_declared.library,
                    cilium_model_channel=named_cilium_plane,
                )
                if binding_issue is not None:
                    unsettled_choices.append(binding_issue)
                    incomplete.append(group.prefix)
                    incomplete_reasons.append((group.prefix, binding_issue))
                    continue
                sources = image_channel_sources(convention, group.paths, source_plane_count)
                channel_labels = _plane_labels((None,) * source_plane_count)
                nucleus = _source_for_category(
                    sources=sources,
                    marker_ids=marker_ids,
                    category=NUCLEUS_MARKER_CATEGORY,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                )
                cilium, signals, cilium_reason = _cilium_sources(
                    sources=sources,
                    marker_ids=marker_ids,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                    named_index=named_cilium_plane,
                )
            elif convention is OME_MULTICHANNELS:
                image_path = group.paths[0]
                bindings = dict(packed_channel_bindings or {})
                file_stains = _ome_file_stains(image_path, bindings, file_reads)
                every_name_names_a_stain = file_stains.every_name_names_a_stain
                source_plane_count = len(file_stains.marker_ids)
                # Over those stand the stains the run folder records: the
                # ones given to every image whose file states the same
                # channel names, then the ones named for this image alone.
                recorded = _recorded_stains(
                    run_folder,
                    _sample_id_for(folder_path, group.prefix, root=root_path),
                    group.paths,
                    convention,
                    folder_channel_assignments,
                    channel_count=source_plane_count,
                    file_reads=file_reads,
                    image_channel_decisions=image_channel_decisions,
                )
                field_declared = folder_declared.with_carried_entries(
                    recorded.marker_entries, scope=recorded.marker_entries_scope
                )
                # Each plane keeps where its stain came from: the file's own
                # channel name, the folder, or the person naming it for the
                # image.
                marker_ids, channel_sources = channel_stains_in_order(
                    file_stains.marker_ids,
                    file_stains.sources,
                    folder_markers=recorded.folder_markers,
                    folder_not_measured=recorded.folder_not_measured,
                    own_markers=recorded.own_markers,
                    own_not_measured=recorded.own_not_measured,
                )
                named_cilium_plane = (
                    packed_cilium_model_channel
                    if recorded.cilium_model_channel is None
                    else recorded.named_cilium_channel(marker_ids, field_declared.library)
                )
                channel_labels = _plane_labels(ome_tiff_planes(image_path, file_reads=file_reads).names)
                if not every_name_names_a_stain:
                    # The image is planned only when its stains settle the
                    # nucleus and the cilium channel; otherwise it is left
                    # out with the choice it still needs.
                    binding_issue = packed_channel_binding_issue(
                        {
                            index: marker_id
                            for index, marker_id in enumerate(marker_ids)
                            if marker_id is not None
                        },
                        marker_library=field_declared.library,
                        cilium_model_channel=named_cilium_plane,
                    )
                    if binding_issue is not None:
                        unsettled_choices.append(binding_issue)
                        incomplete.append(group.prefix)
                        stained = [marker_id for marker_id in marker_ids if marker_id]
                        lacks_nucleus = not any(
                            _category_of(marker_id, field_declared.library)
                            == NUCLEUS_MARKER_CATEGORY
                            for marker_id in stained
                        )
                        lacks_cilium = not any(
                            is_cilium_stain(marker_id, field_declared.library)
                            for marker_id in stained
                        )
                        incomplete_reasons.append(
                            (
                                group.prefix,
                                # With a nucleus and a cilium stain both
                                # there, what is unsettled is which channel
                                # each is read from, and the choice says so.
                                _missing_channel_reason(
                                    channel_labels,
                                    marker_ids,
                                    lacks_nucleus=lacks_nucleus,
                                    lacks_cilium=lacks_cilium,
                                )
                                if lacks_nucleus or lacks_cilium
                                else binding_issue,
                            )
                        )
                        continue
                sources = image_channel_sources(convention, group.paths, source_plane_count)
                nucleus = _source_for_category(
                    sources=sources,
                    marker_ids=marker_ids,
                    category=NUCLEUS_MARKER_CATEGORY,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                )
                cilium, signals, cilium_reason = _cilium_sources(
                    sources=sources,
                    marker_ids=marker_ids,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                    named_index=named_cilium_plane,
                )
            else:
                recorded = _recorded_stains(
                    run_folder,
                    _sample_id_for(folder_path, group.prefix, root=root_path),
                    group.paths,
                    convention,
                    folder_channel_assignments,
                )
                field_declared = folder_declared.with_carried_entries(
                    recorded.marker_entries, scope=recorded.marker_entries_scope
                )
                marker_ids, channel_sources = channel_stains_in_order(
                    *_field_stains(convention, group.paths),
                    folder_markers=recorded.folder_markers,
                    folder_not_measured=recorded.folder_not_measured,
                    named_for_the_run=_stains_named_for_the_run(
                        convention, group.paths, corrections
                    ),
                    own_markers=recorded.own_markers,
                    own_not_measured=recorded.own_not_measured,
                )
                sources = image_channel_sources(convention, group.paths)
                channel_labels = tuple(path.name for path in group.paths)
                nucleus = _source_for_category(
                    sources=sources,
                    marker_ids=marker_ids,
                    category=NUCLEUS_MARKER_CATEGORY,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                )
                cilium, signals, cilium_reason = _cilium_sources(
                    sources=sources,
                    marker_ids=marker_ids,
                    library=field_declared.library,
                    field_prefix=group.prefix,
                    named_index=recorded.named_cilium_channel(
                        marker_ids, field_declared.library
                    ),
                )
        except CarriedMarkerDefinitionRefused as err:
            raise _carried_markers_refused(folder_path, err) from err
        except UnreadableImageFile as err:
            unreadable.append((group.prefix, _sentence(f"{err.path.name} {err.reason}")))
            continue
        except CiliaScopeError as err:
            if (
                convention is not OME_MULTICHANNELS
                or err.code is not CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS
            ):
                raise
            # Each image must settle its own channels. Name every image
            # still needing a choice before a folder run can start.
            channel_refusals.append(err)
            continue
        except (LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
            refusal = pixel_size_unavailable(group.paths, err, file_reads=file_reads)
            uncalibrated.append(group.prefix)
            pixel_size_reports.append(f"{group.prefix}: {refusal.message}")
            continue
        if nucleus is None or cilium is None:
            incomplete.append(group.prefix)
            incomplete_reasons.append(
                (
                    group.prefix,
                    _missing_channel_reason(
                        channel_labels,
                        marker_ids,
                        lacks_nucleus=nucleus is None,
                        lacks_cilium=cilium is None,
                    ),
                )
            )
            continue

        nucleus_source, nucleus_marker = nucleus
        cilium_source, cilium_marker = cilium
        sample_id = _sample_id_for(folder_path, group.prefix, root=root_path)
        decisions = _decisions_with_stored(
            pixel_size_decisions, run_folder, sample_id, group.paths
        )
        try:
            if convention in (PACKED_CHANNELS, OME_MULTICHANNELS):
                pixel_size = _one_file_field_pixel_size(
                    nucleus_source.path, decisions, file_reads, folder_chosen_sources
                )
            else:
                pixel_size = _pixel_size_for(
                    group.paths, convention, decisions, file_reads, folder_chosen_sources
                )
            pixel_size_reports.extend(
                f"{group.prefix}: {report}" for report in pixel_size.reports
            )
        except _UnreadableFieldFile as err:
            unreadable.append((group.prefix, err.sentence))
            continue
        except CiliaScopeError as err:
            # An uncalibrated field, or one whose pixel-size sources
            # conflict, is named and excluded, not defaulted and not
            # raised: one image with no usable pixel size must not abort a
            # delivery of hundreds. Any other planning error (an ambiguous
            # marker) is a real refusal and still propagates.
            conflict = _field_conflict(group.prefix, err)
            if conflict is not None:
                calibration_conflicts.append(conflict)
                continue
            if err.code is not CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE:
                raise
            uncalibrated.append(group.prefix)
            pixel_size_reports.append(f"{group.prefix}: {err.message}")
            continue
        acquisition = _acquisition_metadata(convention, nucleus_source.path, file_reads)
        image_channels = _image_channels(
            sources,
            marker_ids,
            (
                channel_sources
                if channel_sources is not None
                else (marker_id_source,) * len(sources)
            ),
        )
        jobs.append(
            FieldJob(
                sample_id=sample_id,
                source_folder=folder_path,
                field_prefix=group.prefix,
                nucleus_image_source=nucleus_source,
                cilium_image_source=cilium_source,
                nucleus_marker_id=nucleus_marker,
                cilium_marker_id=cilium_marker,
                pixel_size_um=pixel_size.um,
                pixel_size_source=pixel_size.source,
                image_channels=image_channels,
                named_for_the_image=recorded.named_for_the_image(),
                basal_body_suggestion_disabled=recorded.basal_body_suggestion_disabled,
                pixel_size_cross_checked_sources=pixel_size.cross_checked_sources,
                pixel_size_cross_check_drift_warning_um_per_px=(
                    pixel_size.cross_check_drift_warning_um_per_px
                ),
                pixel_size_cross_checked_stated_um_per_px=(
                    pixel_size.cross_checked_stated_um_per_px
                ),
                pixel_size_stated_by_channel=pixel_size.stated_by_channel,
                nucleus_marker_id_source=(
                    _channel_source(
                        channel_sources, sources, nucleus_source, marker_id_source
                    )
                ),
                cilium_marker_id_source=(
                    _channel_source(
                        channel_sources, sources, cilium_source, marker_id_source
                    )
                ),
                source_plane_count=(
                    source_plane_count
                    if convention in (PACKED_CHANNELS, OME_MULTICHANNELS)
                    else None
                ),
                overlay_derived=packed_colour_overlay,
                signal_image_sources=signals,
                signal_marker_id_sources=tuple(
                    _channel_source(
                        channel_sources, sources, signal_source, marker_id_source
                    )
                    for _marker, signal_source in signals
                ),
                cilium_model_channel_named=cilium_reason == "named",
                microscope=acquisition.get("microscope"),
                objective=acquisition.get("objective"),
                marker_entries=field_declared.entries_to_carry(
                    channel.marker_id for channel in image_channels
                ),
            )
        )

    if channel_refusals:
        first = channel_refusals[0]
        raise CiliaScopeError(
            code=first.code,
            message="\n".join(refusal.message for refusal in channel_refusals),
            context=first.context,
        )
    if unsettled_choices and not jobs:
        # No image of the folder can be planned until a person makes the
        # choice: the folder is refused with it. When some images are
        # planned, the others are listed as incomplete beside them.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=unsettled_choices[0],
            context={"folder": str(folder_path)},
        )
    return FolderPlan(
        folder=folder_path,
        convention=convention,
        jobs=tuple(jobs),
        skipped=tuple(survey.unmatched),
        incomplete=tuple(incomplete),
        incomplete_reasons=tuple(incomplete_reasons),
        uncalibrated=tuple(uncalibrated),
        pixel_size_reports=tuple(pixel_size_reports),
        calibration_conflicts=tuple(calibration_conflicts),
        unreadable=tuple(unreadable),
    )


def plan_folder(
    folder: str | Path,
    *,
    convention_name: str | None = None,
    convention: ChannelConvention | None = None,
    marker_library: MarkerLibrary | None = None,
    cohort_root: str | Path | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    run_folder: str | Path | None = None,
    file_reads: PixelSizeFileReads | None = None,
    stain_corrections: StainCorrections | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> FolderPlan:
    """Plan a job or record an exclusion for each field. Preserve a supplied convention.
    Image-specific cilium inputs take priority over folder and packed-channel
    choices. Set aside exceptions before requiring a single segmentation stain.

    Explicit calibration decisions take priority. Without a package, a folder value
    can override a saved conflict choice but never a hand-kept value. Retain the file
    calibration (µm/px) when it agrees with the folder value.
    """

    (plan,) = _held_to_one_cilium_stain(
        (
            _planned_folder(
                folder,
                convention_name=convention_name,
                convention=convention,
                marker_library=marker_library,
                cohort_root=cohort_root,
                packed_channel_bindings=packed_channel_bindings,
                pixel_size_decisions=pixel_size_decisions,
                run_folder=run_folder,
                file_reads=file_reads,
                stain_corrections=stain_corrections,
                packed_cilium_model_channel=packed_cilium_model_channel,
                image_channel_decisions=image_channel_decisions,
            ),
        )
    )
    return plan


def _held_to_one_cilium_stain(plans: Sequence[FolderPlan]) -> tuple[FolderPlan, ...]:
    """Set aside per-image cilium-stain exceptions and require one segmentation stain
    across the remaining jobs. Signal markers may vary independently.
    """

    on_another_stain = images_on_another_cilium_stain(
        (job.sample_id, job.cilium_marker_id, not job.named_for_the_image.is_empty())
        for plan in plans
        for job in plan.jobs
    )
    by_name = {image.name: image for image in on_another_stain}
    held = tuple(
        replace(
            plan,
            jobs=tuple(job for job in plan.jobs if job.sample_id not in by_name),
            on_another_cilium_stain=tuple(
                by_name[job.sample_id] for job in plan.jobs if job.sample_id in by_name
            ),
        )
        for plan in plans
    )
    require_one_cilium_stain(
        (job.sample_id, job.cilium_marker_id) for plan in held for job in plan.jobs
    )
    return held


def _carried_markers_refused(
    folder_path: Path, err: CarriedMarkerDefinitionRefused
) -> CiliaScopeError:
    """A run folder record whose carried marker definitions cannot be used, as a planning refusal.

    The folder is not planned without them: the stains the record names
    would be read as other stains, or as none.
    """

    return CiliaScopeError(
        code=CiliaScopeErrorCode.WORKSPACE_LEDGER_UNREADABLE,
        message=str(err),
        context={"folder": str(folder_path)},
    )


@dataclass(frozen=True)
class _RecordedStains:
    """The stains the run folder records for one field, by channel position.

    The folder's channel assignment for the field's channel layout and the
    field's own record of settings are kept apart, because a stain named
    for the whole run stands between them
    (:func:`channel_stains_in_order`). ``folder_markers`` and
    ``folder_not_measured`` are the stains the folder's assignment gives
    the field and the positions it declares not measured. ``own_markers``
    are the stains named for the image alone, each with its source, and
    ``own_not_measured`` the positions declared not measured for it alone.
    ``marker_entries`` are the marker definitions the record holding the
    image's own decisions carries (its record of settings, or for an image
    with a package the package), and ``marker_entries_scope`` names that
    record in a refusal. ``cilium_model_channel`` is the position of the channel named
    as the one the cilium model reads, ``None`` when neither record names
    one, and ``cilium_model_channel_from_folder`` says whether that name is
    the folder's rather than the image's own.
    """

    folder_markers: Mapping[int, str] = field(default_factory=dict)
    folder_not_measured: frozenset[int] = frozenset()
    own_markers: Mapping[int, tuple[str, str]] = field(default_factory=dict)
    own_not_measured: frozenset[int] = frozenset()
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    marker_entries_scope: str = "the image's record of settings"
    cilium_model_channel: int | None = None
    cilium_model_channel_from_folder: bool = False
    basal_body_suggestion_disabled: bool = False

    def named_for_the_image(self) -> NamedForTheImage:
        """The image's own channel decisions, to be kept in its field record with its package."""

        return NamedForTheImage(
            markers=dict(self.own_markers),
            not_measured=self.own_not_measured,
            cilium_model_channel=(
                None if self.cilium_model_channel_from_folder else self.cilium_model_channel
            ),
        )

    def named_cilium_channel(
        self, marker_ids: Sequence[str | None], library: MarkerLibrary
    ) -> int | None:
        """Return the named cilium-model channel index for ``marker_ids``.

        Keeps an image-level choice as recorded. Drops a folder-level choice via
        :func:`~ciliascope.knowledge.channels.input_bindings.cilium_channel_name_kept`
        if this image gave that channel a non-cilium stain.
        """

        if not self.cilium_model_channel_from_folder:
            return self.cilium_model_channel
        return cilium_channel_name_kept(
            _declared_channels(dict(enumerate(marker_ids))),
            library,
            self.cilium_model_channel,
        )


def _folder_stains_by_position(
    paths: Sequence[Path],
    convention: ChannelConvention,
    folder_assignments: Sequence[FolderChannelStains],
    channel_count: int,
    file_reads: PixelSizeFileReads | None = None,
) -> tuple[FolderChannelStains | None, dict[int, str], frozenset[int]]:
    """The run folder's channel assignment for an image's layout, by channel position.

    The assignment recorded for the layout of the image whose files are
    ``paths`` (``None`` when the folder records none for it), the stain it
    gives each position and the positions it declares not measured. A
    position past ``channel_count``, the number of channels the image is
    planned with, is left out.
    """

    assignment = folder_channel_stains_for(
        folder_assignments, channel_layout(paths, convention, file_reads=file_reads)
    )
    if assignment is None:
        return None, {}, frozenset()
    by_position, not_measured = assignment.by_position(paths, convention, file_reads=file_reads)
    return (
        assignment,
        {index: marker for index, marker in by_position.items() if 0 <= index < channel_count},
        frozenset(index for index in not_measured if 0 <= index < channel_count),
    )


def _recorded_stains(
    run_folder: str | Path | None,
    sample_id: str,
    paths: Sequence[Path],
    convention: ChannelConvention,
    folder_assignments: Sequence[FolderChannelStains],
    *,
    channel_count: int | None = None,
    file_reads: PixelSizeFileReads | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> _RecordedStains:
    """Collect in-range channel decisions. Prefer unsaved image choices, then field
    settings, then the field record. The image’s cilium input overrides the folder
    choice.
    """

    if run_folder is None and not image_channel_decisions:
        return _RecordedStains()
    count = len(paths) if channel_count is None else int(channel_count)
    field_dir = None if run_folder is None else Path(run_folder) / FIELDS_DIRNAME / sample_id
    own_markers: dict[int, tuple[str, str]] = {}
    own_not_measured: set[int] = set()
    named: int | None = None
    named_by_folder = False
    assignment, folder_markers, folder_not_measured = _folder_stains_by_position(
        paths, convention, folder_assignments, count, file_reads
    )
    if assignment is not None:
        named = assignment.cilium_model_channel_position(paths, convention, file_reads=file_reads)
        if named is not None and not 0 <= named < count:
            named = None
        named_by_folder = named is not None
    settings = (image_channel_decisions or {}).get(sample_id)
    if settings is None and field_dir is not None:
        settings = read_field_settings(field_dir)
    if field_dir is None and settings is None:
        settings = FieldSettings()
    if settings is not None:
        own = settings.named_for_the_image()
        marker_entries = settings.marker_entries
        marker_entries_scope = f"the record of settings of {sample_id}"
        skip = settings.basal_body_suggestion_disabled
    else:
        damaged = False
        try:
            package = read_package_channel_declaration(field_dir / PACKAGE_DIRNAME)
        except ValueError:
            # A package manifest whose marker definitions cannot be read
            # declares nothing usable, as an unreadable record of settings
            # does: the image is planned without decisions of its own.
            package = None
            damaged = True
        try:
            own = (
                NamedForTheImage()
                if damaged
                else NamedForTheImage.from_record(read_field_record(field_dir))
            )
        except ValueError:
            own = NamedForTheImage()
        marker_entries = (
            read_package_marker_entries(field_dir / PACKAGE_DIRNAME) if not own.is_empty() else ()
        )
        skip = package is not None and package.basal_body_suggestion_disabled
        marker_entries_scope = f"the package of {sample_id}"
    if own.cilium_model_channel is not None and 0 <= own.cilium_model_channel < count:
        named = int(own.cilium_model_channel)
        named_by_folder = False
    for index, (marker_id, source) in own.markers.items():
        if 0 <= index < count:
            own_markers[index] = (marker_id, source)
    for index in own.not_measured:
        if 0 <= index < count:
            own_not_measured.add(index)
            own_markers.pop(index, None)
    return _RecordedStains(
        folder_markers=folder_markers,
        folder_not_measured=folder_not_measured,
        own_markers=own_markers,
        own_not_measured=frozenset(own_not_measured),
        marker_entries=marker_entries,
        marker_entries_scope=marker_entries_scope,
        basal_body_suggestion_disabled=skip,
        cilium_model_channel=named,
        cilium_model_channel_from_folder=named_by_folder,
    )


def channel_stains_in_order(
    file_marker_ids: Sequence[str | None],
    file_marker_id_sources: Sequence[str],
    *,
    folder_markers: Mapping[int, str] | None = None,
    folder_not_measured: Collection[int] = (),
    named_for_the_run: Mapping[int, str] | None = None,
    own_markers: Mapping[int, tuple[str, str]] | None = None,
    own_not_measured: Collection[int] = (),
) -> tuple[tuple[str | None, ...], tuple[str, ...]]:
    """Resolve markers and their sources in increasing priority order. Apply file
    stains, folder settings, run-wide corrections and finally image-specific choices,
    including explicit exclusions.
    """

    stains = list(file_marker_ids)
    sources = list(file_marker_id_sources)
    for index in folder_not_measured:
        stains[index] = None
        sources[index] = FOLDER_CHANNEL_STAIN_SOURCE
    for index, marker_id in (folder_markers or {}).items():
        stains[index] = marker_id
        sources[index] = FOLDER_CHANNEL_STAIN_SOURCE
    for index, marker_id in (named_for_the_run or {}).items():
        stains[index] = marker_id
        sources[index] = "user_confirmed"
    for index, (marker_id, source) in (own_markers or {}).items():
        stains[index] = marker_id
        sources[index] = source
    for index in own_not_measured:
        stains[index] = None
        sources[index] = "user_confirmed"
    return tuple(stains), tuple(sources)


def stains_taken_without_own_record(
    paths: Sequence[str | Path],
    convention: ChannelConvention,
    folder_assignments: Sequence[FolderChannelStains],
    *,
    stain_corrections: StainCorrections | None = None,
    plane_bindings: Mapping[int, str] | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> tuple[dict[int, str], tuple[int, ...]]:
    """Return ``(stains_by_position, sorted_not_measured_positions)`` for an image
    without image-only overrides, applying :func:`channel_stains_in_order` to file
    stains, ``folder_assignments``, and (for non-OME conventions)
    ``stain_corrections``.

    Uses ``plane_bindings`` for OME-TIFFs (:func:`_ome_file_stains`) and raises
    ``ValueError`` for ``PACKED_CHANNELS`` (channel stacks/overlays have no channel
    layout).
    """

    files = tuple(Path(path) for path in paths)
    file_reads = file_reads_or_new(file_reads)
    if convention.name == PACKED_CHANNELS.name:
        raise ValueError("a channel stack has no channel layout to take a folder's stains for")
    named_for_the_run: dict[int, str] = {}
    if convention.name == OME_MULTICHANNELS.name:
        ome = _ome_file_stains(files[0], dict(plane_bindings or {}), file_reads)
        file_marker_ids, file_sources = ome.marker_ids, ome.sources
    else:
        file_marker_ids, file_sources = _field_stains(convention, files)
        named_for_the_run = _stains_named_for_the_run(
            convention, files, stain_corrections or {}
        )
    _assignment, folder_markers, folder_not_measured = _folder_stains_by_position(
        files, convention, folder_assignments, len(file_marker_ids), file_reads
    )
    marker_ids, _sources = channel_stains_in_order(
        file_marker_ids,
        file_sources,
        folder_markers=folder_markers,
        folder_not_measured=folder_not_measured,
        named_for_the_run=named_for_the_run,
    )
    return (
        {
            index: marker_id
            for index, marker_id in enumerate(marker_ids)
            if marker_id is not None and names_a_stain(marker_id)
        },
        tuple(sorted(index for index in folder_not_measured if marker_ids[index] is None)),
    )


def image_channel_sources(
    convention: ChannelConvention,
    paths: Sequence[str | Path],
    plane_count: int | None = None,
) -> tuple[ImagePlaneSource, ...]:
    """Return file-order :class:`~ciliascope.io.source.image_planes.ImagePlaneSource`
    entries matching package channel positions: ``plane_count`` planes of
    ``paths[0]`` for OME-TIFF or packed stacks, or one whole file per entry of
    ``paths``.

    Raises ``ValueError`` when a one-file convention omits ``plane_count``.
    """

    if convention.name in (PACKED_CHANNELS.name, OME_MULTICHANNELS.name):
        if plane_count is None:
            raise ValueError(f"the planes of {Path(paths[0]).name} were not counted")
        return tuple(ImagePlaneSource(Path(paths[0]), index) for index in range(int(plane_count)))
    return tuple(ImagePlaneSource(Path(path)) for path in paths)


def image_channel_sources_of_files(
    convention: ChannelConvention, paths: Sequence[str | Path]
) -> tuple[ImagePlaneSource, ...]:
    """Like :func:`image_channel_sources`, counting planes from the OME header or packed
    pixel array without requiring readable pixel-size metadata. Raises ``OSError`` or
    ``ValueError`` if unreadable.
    """

    if convention.name == OME_MULTICHANNELS.name:
        return image_channel_sources(convention, paths, ome_tiff_plane_count(paths[0]))
    if convention.name == PACKED_CHANNELS.name:
        planes = read_packed_channel_first(Path(paths[0])).shape[0]
        return image_channel_sources(convention, paths, int(planes))
    return image_channel_sources(convention, paths)


def _image_channels(
    sources: Sequence[ImagePlaneSource],
    marker_ids: Sequence[str | None],
    marker_id_sources: Sequence[str],
) -> tuple[FieldChannel, ...]:
    """Every channel of a field's image in file order, with the stain planned for each.

    A stain that names none (``unknown-stain`` read from a file) is no
    stain, as for a channel nothing names.
    """

    return tuple(
        FieldChannel(
            source=source,
            marker_id=marker_id if names_a_stain(marker_id) else None,
            marker_id_source=marker_id_source,
        )
        for source, marker_id, marker_id_source in zip(
            sources, marker_ids, marker_id_sources, strict=True
        )
    )


def _channel_source(
    channel_sources: Sequence[str] | None,
    sources: Sequence[ImagePlaneSource],
    chosen: ImagePlaneSource,
    marker_id_source: str,
) -> str:
    """How the stain of the channel a job reads was determined."""

    if channel_sources is None:
        return marker_id_source
    return channel_sources[list(sources).index(chosen)]


def _decisions_with_stored(
    pixel_size_decisions: PixelSizeDecisions | None,
    run_folder: str | Path | None,
    sample_id: str,
    paths: Sequence[Path],
) -> PixelSizeDecisions | None:
    """Keep an explicit field decision. Otherwise consult the package or field settings.
    Without a package manifest, a folder value may replace a conflict choice but
    never a hand-kept value.
    """

    if run_folder is None or not paths:
        return pixel_size_decisions
    key = pixel_size_decision_key(paths[0])
    if pixel_size_decisions and key in pixel_size_decisions:
        return pixel_size_decisions
    stored = _stored_decision(run_folder, sample_id, paths)
    package_manifest = (
        Path(run_folder) / FIELDS_DIRNAME / sample_id / PACKAGE_DIRNAME / "sample.yaml"
    )
    if not isinstance(stored, KeptPixelSize) and not package_manifest.is_file():
        # No value entered for this image on its own: the folder's value,
        # if one was entered, stands in place of a source chosen in a
        # conflict.
        folder = read_folder_pixel_size(run_folder)
        if folder is not None:
            stored = folder
    if stored is None:
        return pixel_size_decisions
    return {**(pixel_size_decisions or {}), key: stored}


def _stored_decision(
    run_folder: str | Path,
    sample_id: str,
    paths: Sequence[Path],
) -> float | KeptPixelSize | ChosenPixelSize | FolderPixelSize | None:
    """The decision the run folder records for one field's image, if any.

    Read from the field's package, or, for a field with no package, from
    its record of settings. ``None`` when neither records one, and when
    the field record names a nucleus image that is not one of ``paths``
    (the package belongs to other images).
    """

    field_dir = Path(run_folder) / FIELDS_DIRNAME / sample_id
    package_dir = field_dir / PACKAGE_DIRNAME
    if (package_dir / "sample.yaml").is_file():
        stored = package_pixel_size_decision(package_dir)
    else:
        # An image with no package keeps what a person decided about it in
        # its record of settings.
        settings = read_field_settings(field_dir)
        stored = None if settings is None else settings.pixel_size_decision()
    if stored is None:
        return None
    record = read_field_record(field_dir) or {}
    recorded_image = record.get("nucleus_image")
    if isinstance(recorded_image, str) and pixel_size_decision_key(recorded_image) not in {
        pixel_size_decision_key(path) for path in paths
    }:
        return None
    return stored


def _field_conflict(
    field_prefix: str, err: CiliaScopeError
) -> FieldCalibrationConflict | None:
    """Translate a calibration conflict into a field notice. If the image supplies no
    value, direct the reader to the sidecar or saved record. Return None for other
    errors.
    """

    if err.code is not CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
        return None
    suggested = err.context.get("suggested_source")
    pixel_sizes_um = tuple(
        (str(entry["source"]), float(entry["pixel_size_um"]))
        for entry in err.context.get("calibrations") or ()
    )
    # The value written into the suggested argument is the suggested
    # source's own, wherever the conflict lists that source.
    suggested_value = next(
        (value for source, value in pixel_sizes_um if suggested and source == str(suggested)),
        None,
    )
    statement = str(err.context.get("statement") or err.message)
    image = err.context.get("image_path")
    if not image:
        message = statement
    elif not any(
        source in IMAGE_STATED_PIXEL_SIZE_SOURCES for source, _value in pixel_sizes_um
    ):
        # Only records kept beside the image disagree; neither is a value
        # the image states, so a choice cannot settle it.
        message = f"{statement} Correct the record that is wrong."
    elif suggested_value is not None:
        value = pixel_size_value_text(suggested_value)
        message = (
            f"{statement} Confirm the image's own value in the plugin's Load images "
            "tab, or for a command-line run pass "
            f"--confirm-pixel-size \"{image}={value}\"."
        )
    else:
        message = (
            f"{statement} Choose the right value in the plugin's Load images tab, "
            "or for a command-line run pass "
            f"--confirm-pixel-size \"{image}=V\" with V the value the image "
            "was taken at."
        )
    return FieldCalibrationConflict(
        field_prefix=field_prefix,
        suggested_source=None if not suggested else str(suggested),
        pixel_sizes_um=pixel_sizes_um,
        message=message,
    )


def _acquisition_metadata(
    convention: ChannelConvention,
    image_path: Path,
    file_reads: PixelSizeFileReads | None = None,
) -> dict[str, MetadataSlot]:
    """The microscope and objective a field's acquisition sidecar records.

    Only a Leica delivery carries such a sidecar; it is read with the
    convention the folder was planned under, so the sidecar is named exactly
    as the plugin names it for the same files. A sidecar that cannot be
    used, because it does not parse or describes an image of other pixel
    counts, supplies no instrument; the field's pixel-size report says why.
    """

    if convention.vendor != "leica":
        return {}
    return leica_acquisition_metadata(
        (image_path,), channel_conventions=(convention,), file_reads=file_reads
    )


def signal_marker_declaration(job: FieldJob) -> tuple[str, ...]:
    """The signal markers a field carries, in the order its package binds them."""

    return tuple(marker_id for marker_id, _source in job.signal_image_sources)


ChannelDeclaration = tuple[str, tuple[str, ...]]
"""What one table of a run is measured under: the stain the cilia are found
on, and the signal markers measured in each cilium."""


@dataclass(frozen=True)
class ImageOnAnotherCiliumStain:
    """An image whose own channel decisions have its cilia found on another stain than the others'.

    Attributes
    ----------
    name : str
        The image's sample id.
    stain : str
        The marker its cilia would be found on.
    others_stain : str
        The marker the images that follow the folder's channel assignment
        find theirs on.
    """

    name: str
    stain: str
    others_stain: str

    @property
    def code(self) -> CiliaScopeErrorCode:
        """The code its failure is reported under.

        It is the code a folder that cannot be measured under one
        declaration is refused with.
        """

        return CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS

    @property
    def reason(self) -> str:
        """The one sentence its failure is reported with."""

        return (
            f"its cilia would be found on {self.stain}, and the other images' "
            f"on {self.others_stain}"
        )

    def as_record(self) -> dict[str, str]:
        """The image as a run record and ``batch plan`` list it, with its sentence."""

        return {
            "sample_id": self.name,
            "cilium_marker_id": self.stain,
            "others_cilium_marker_id": self.others_stain,
            "reason": self.reason,
        }


def images_on_another_cilium_stain(
    images: Iterable[tuple[str, str, bool]],
) -> tuple[ImageOnAnotherCiliumStain, ...]:
    """Return :class:`ImageOnAnotherCiliumStain` entries for images whose own channel
    decisions assign a different cilium stain than the single stain shared by all
    images without own decisions.

    Returns ``()`` when zero or multiple folder-level stains exist, leaving whole-run
    refusal to :func:`require_one_cilium_stain`.
    """

    listed = tuple(images)
    folder_stains = {stain for _name, stain, own in listed if not own}
    if len(folder_stains) != 1:
        return ()
    (folder_stain,) = folder_stains
    return tuple(
        ImageOnAnotherCiliumStain(name=name, stain=stain, others_stain=folder_stain)
        for name, stain, own in listed
        if own and stain != folder_stain
    )


def require_one_cilium_stain(images: Iterable[tuple[str, str]]) -> None:
    """Raise ``CiliaScopeError`` (``CONVENTION_PATTERN_AMBIGUOUS``), naming images per
    stain, if remaining images find cilia on more than one stain so masks from
    different stains never share one table.
    """

    by_stain: dict[str, list[str]] = {}
    for name, stain in images:
        by_stain.setdefault(stain, []).append(name)
    if len(by_stain) <= 1:
        return
    described = "; ".join(
        f"{', '.join(names)}: cilia found on {stain}" for stain, names in sorted(by_stain.items())
    )
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
        message=(
            f"the images of this run find their cilia on different stains ({described}); "
            "masks found on two stains are not measured together, so run the images "
            "of each stain apart"
        ),
        context={"cilium_stains": {stain: names for stain, names in sorted(by_stain.items())}},
    )


def signal_markers_of_run(images: Iterable[tuple[str, tuple[str, ...], bool]]) -> tuple[str, ...]:
    """Return the sorted union of signal markers profiled across the run, raising
    ``CiliaScopeError`` (``CONVENTION_PATTERN_AMBIGUOUS``) if images without own
    channel decisions disagree on their signal markers. Disagreement among
    folder-following images indicates an incomplete delivery. Per-image exceptions
    may carry fewer markers and record empty ``missing_channel`` cells for the rest.
    """

    listed = tuple(images)
    following: dict[tuple[str, ...], list[str]] = {}
    for name, signals, own in listed:
        if not own:
            following.setdefault(tuple(signals), []).append(name)
    if len(following) > 1:
        described = "; ".join(
            f"{', '.join(names)}: {', '.join(signals) if signals else 'no signal marker'}"
            for signals, names in sorted(following.items())
        )
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
            message=(
                "images of this run that follow the folder's channel assignment carry "
                f"different signal markers ({described}); an image lacking a signal "
                "channel the others carry is incomplete, so complete or remove it, or "
                "declare the channel not measured for that image alone"
            ),
            context={
                "signal_markers": {
                    ", ".join(signals) or "none": names
                    for signals, names in sorted(following.items())
                }
            },
        )
    return tuple(sorted({marker for _name, signals, _own in listed for marker in signals}))


def plan_folders(
    folders: Sequence[str | Path],
    *,
    convention_name: str | None = None,
    convention: ChannelConvention | None = None,
    cohort_root: str | Path | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    run_folder: str | Path | None = None,
    file_reads: PixelSizeFileReads | None = None,
    stain_corrections: StainCorrections | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> tuple[FolderPlan, ...]:
    """Plan folders in order and enforce one segmentation stain across the run. With a
    specified convention, ignore folders without matching fields only if another
    folder supplies matches.
    """

    if convention is not None and convention_name is not None:
        raise ValueError(
            "give the channel convention by name or as itself, not both "
            f"({convention_name!r} and {convention.name!r})"
        )
    if convention_name is not None and convention_name not in (
        OME_MULTICHANNELS.name,
        PACKED_CHANNELS.name,
    ):
        convention = resolve_convention(
            Path(folders[0]) if folders else Path(),
            (),
            convention_name=convention_name,
        )
        convention_name = None
    if convention is not None and convention not in (
        OME_MULTICHANNELS,
        PACKED_CHANNELS,
    ):
        grouping = [
            folder
            for folder in folders
            if Path(folder).is_dir()
            and survey_folder(folder_tiffs(Path(folder)), convention).fov_groups
        ]
        if grouping:
            folders = grouping

    reads = file_reads_or_new(file_reads)
    return _held_to_one_cilium_stain(
        tuple(
            _planned_folder(
                folder,
                convention_name=convention_name,
                convention=convention,
                cohort_root=cohort_root,
                packed_channel_bindings=packed_channel_bindings,
                pixel_size_decisions=pixel_size_decisions,
                run_folder=run_folder,
                file_reads=reads,
                stain_corrections=stain_corrections,
                packed_cilium_model_channel=packed_cilium_model_channel,
                image_channel_decisions=image_channel_decisions,
            )
            for folder in folders
        )
    )


__all__ = [
    "CILIUM_MARKER_CATEGORY",
    "SAMPLE_ID_RECIPE_ID",
    "NUCLEUS_MARKER_CATEGORY",
    "ChannelDeclaration",
    "FieldChannel",
    "cilium_model_and_signal_positions",
    "FieldJob",
    "FolderPlan",
    "NAME_THE_CILIUM_CHANNEL",
    "channel_stains_in_order",
    "folder_tiffs",
    "require_one_cilium_stain",
    "signal_markers_of_run",
    "image_channel_sources",
    "image_channel_sources_of_files",
    "packed_channel_binding_issue",
    "read_folder_layout",
    "plan_folder",
    "plan_folders",
    "channel_convention_record",
    "resolve_convention",
    "stains_taken_without_own_record",
]
