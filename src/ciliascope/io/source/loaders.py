"""Pluggable sample loaders for raw image-plus-companion file layouts.

A SampleLoader recognises a particular file layout on disk and turns it
into a channel-first pixel stack plus the metadata downstream consumers
need (pixel-size calibration, suggested sample id, source paths, channel
markers, per-channel layer names). The registry is extensible: a loader
that implements :class:`SampleLoader` plugs in here without consumer-side
changes.

Two methods serve every consumer:

- ``loader.read(paths)`` returns a :class:`SampleRead` with the pixels. A
  notebook, a folder run, or the napari plugin all read a sample this
  way; the plugin then turns the read into image layers in its own adapter.
- ``loader.metadata(paths)`` reads format and calibration without loading
  pixel data, for the CLI ``ciliascope io probe`` subcommand.

Nothing here touches a viewer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ciliascope.io.source.folder_survey import FovGroup

import numpy as np
import tifffile

from ciliascope.contracts.channels import (
    ChannelAssignment,
    SampleChannels,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PixelSizeCalibration,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    convention_marker_source,
    field_key,
    find_matching_rule,
    match_convention,
    read_convention_stains,
)
from ciliascope.io.source.channel_naming import (
    NoMatchingConvention,
    raise_convention_pattern_ambiguous,
    _channel_index_for,
    _registered_conventions,
    _resolve_convention_for,
    _resolve_siblings_under,
    _strip_sibling_suffix,
)
from ciliascope.io.source.image_planes import (
    live_plane_indices as live_plane_indices,
)
from ciliascope.io.source.image_planes import (
    ImagePlaneSource,
    _require_two_dimensional_planes,
    image_plane_facts,
    kept_plane_indices,
    packed_channel_layout,
    read_image_plane,
    read_packed_planes,
    shape_words,
    squeeze_series_layout,
)
from ciliascope.io.calibration.image_pixel_size import (
    FilesCalibration,
    files_calibration,
)
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.io.source.tiff_header import (
    TiffHeaderFacts,
    UNREADABLE_TIFF_ERRORS as _NOT_A_READABLE_TIFF,
    read_tiff_header_facts as _read_tiff_header_facts,
)
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    resolve_marker_id,
)


def _marker_ids_for_channel_names(
    channel_names: tuple[str | None, ...],
) -> tuple[str | None, ...]:
    """Resolve a tuple of OME-XML channel names to marker_ids.

    Names resolve in this machine's marker library: the built-in markers and
    those declared in the user marker library.
    """

    library = local_declared_markers().library
    return tuple(
        resolve_marker_id(name, library) if isinstance(name, str) else None
        for name in channel_names
    )


def channels_from_marker_ids(
    marker_ids: tuple[str | None, ...],
    *,
    display_names: tuple[str | None, ...] | None = None,
    marker_id_source: str = "inferred",
    unnamed_source: str | None = None,
    source_plane_indices: tuple[int, ...] | None = None,
) -> SampleChannels:
    """Build a SampleChannels from a loader's per-channel marker_id tuple.

    Parameters
    ----------
    marker_ids : tuple[str | None, ...]
        The marker the convention machinery or marker-library resolver
        returned for each channel; an empty or ``None`` entry becomes the
        ``unknown-stain`` sentinel.
    display_names : tuple[str | None, ...] | None
        Display name of each channel; a missing or empty one becomes the
        marker id upper-cased.
    marker_id_source : str
        Source of each named marker. ``inferred`` by default: a loader read
        the marker from a filename or metadata convention, not from
        annotator input. Callers that carry explicit user-confirmed
        assignments pass ``user_confirmed``.
    unnamed_source : str | None
        When given, the source of a channel that got no marker. A convention
        a person wrote confirms the markers its rules name; a channel none of
        its rules names was not confirmed as anything, so it must not inherit
        ``user_confirmed``.
    source_plane_indices : tuple[int, ...] | None
        Parallel to ``marker_ids``: the physical plane behind each channel,
        when a packed acquisition is re-stacked after empty physical planes
        are removed.

    Returns
    -------
    SampleChannels
        One assignment per entry of ``marker_ids``, indexed in order.

    Raises
    ------
    ValueError
        If ``source_plane_indices`` is not the same length as ``marker_ids``.
    """

    if source_plane_indices is not None and len(source_plane_indices) != len(
        marker_ids
    ):
        raise ValueError(
            "source_plane_indices must contain one physical plane for each "
            "logical marker slot"
        )

    assignments: list[ChannelAssignment] = []
    for index, role in enumerate(marker_ids):
        marker_id = role if role else UNKNOWN_STAIN_MARKER_ID
        if display_names is not None and index < len(display_names):
            display_name = display_names[index] or marker_id.upper()
        else:
            display_name = marker_id.upper()
        assignments.append(
            ChannelAssignment(
                index=index,
                marker_id=marker_id,
                marker_id_source=(
                    marker_id_source
                    if role or unnamed_source is None
                    else unnamed_source
                ),
                display_name=display_name,
                source_plane_index=(
                    source_plane_indices[index]
                    if source_plane_indices is not None
                    else None
                ),
            )
        )
    return SampleChannels(assignments=tuple(assignments))


def microscope_name_for_vendor(vendor: str | None) -> str | None:
    """Display microscope name for a channel-convention vendor id.

    A convention's ``vendor`` field is the authoritative acquisition-vendor
    identifier (``"leica"``, ``"keyence"``). Returns it restyled for display
    (``"Leica"``, ``"Keyence"``), or ``None`` when the convention declares no
    vendor. A microscope name is recorded only when the vendor is known.
    """

    if not vendor:
        return None
    return vendor.capitalize()


def loader_vendor_microscope(
    source_paths: Sequence[Path],
    *,
    convention_registry: Sequence[ChannelConvention] | None = None,
) -> str | None:
    """Microscope implied by the acquisition-vendor convention claiming the files.

    Parameters
    ----------
    source_paths : Sequence[Path]
        The sample's files; only the first file's name is read.
    convention_registry : Sequence[ChannelConvention] | None
        Conventions to resolve against; the registered channel-sibling
        conventions when ``None``.

    Returns
    -------
    str | None
        The vendor of the one channel-sibling convention claiming the first
        file, as a display name (:func:`microscope_name_for_vendor`).
        ``None`` when no convention, or one without a vendor, claims the
        files (a generic OME-TIFF, a non-vendor filename, or an empty set),
        so the value is recorded only when the vendor is known.

    Raises
    ------
    CiliaScopeError
        With code ``CONVENTION_PATTERN_AMBIGUOUS`` when more than one
        convention claims the first file.
    """

    paths = tuple(Path(p) for p in source_paths)
    if not paths:
        return None
    try:
        convention = (
            _resolve_convention_for(paths[0], registry=convention_registry)
            if convention_registry is not None
            else _resolve_convention_for(paths[0])
        )
    except NoMatchingConvention:
        return None
    return microscope_name_for_vendor(convention.vendor)


def logical_channel_layer_paths(
    source_paths: tuple[Path, ...],
    *,
    image_layer_count: int,
    source_plane_indices: tuple[int, ...] | None = None,
) -> tuple[Path, ...]:
    """Return path-like keys paired one-to-one with loaded image layers.

    Physical ``source_paths`` feed source fingerprinting and export checks.
    These logical keys are for layer naming and path-indexed UI maps only.

    Parameters
    ----------
    source_paths : tuple[Path, ...]
        The physical source files.
    image_layer_count : int
        The number of image layers (channels) loaded.
    source_plane_indices : tuple[int, ...] | None
        The file plane behind each layer, for a load from one multi-plane
        file; used only when it has one entry per layer.

    Returns
    -------
    tuple[Path, ...]
        The physical paths when there is one per layer (an ordinary
        one-file-per-channel load). For one source and several layers,
        stable channel-suffix names ``<stem>--C<NN><suffix>`` beside the
        source, ``NN`` the plane index (or the layer index when plane
        indices are not given), so layer naming renders ``C00``/``C02``
        instead of generic channel labels. Otherwise the physical paths
        unchanged.
    """

    paths = tuple(Path(path) for path in source_paths)
    if len(paths) == image_layer_count:
        return paths
    if len(paths) == 1 and image_layer_count > 1:
        source = paths[0]
        if (
            source_plane_indices is not None
            and len(source_plane_indices) == image_layer_count
        ):
            indices = tuple(int(index) for index in source_plane_indices)
        else:
            indices = tuple(range(image_layer_count))
        return tuple(
            source.with_name(f"{source.stem}--C{index:02d}{source.suffix}")
            for index in indices
        )
    return paths


@dataclass(frozen=True)
class SampleRead:
    """What a SampleLoader reads from disk: pixels plus sample metadata.

    Attributes
    ----------
    channel_stack : np.ndarray
        The pixel data with the channel axis first, one plane per channel in
        channel order.
    layer_names : tuple[str, ...]
        Each channel's display name (``"<sample> C<NN> (<marker>)"``).
    display_marker_ids : tuple[str | None, ...]
        The marker each channel's display styling is keyed on: the loader's
        own inference, ``None`` where it inferred none.
    calibration : PixelSizeCalibration | None
        The pixel size the files record; see Notes for when it is ``None``.
    source_paths : tuple[Path, ...]
        The physical source files.
    sample_id_suggestion : str
        The sample id the loader proposes.
    channels : SampleChannels
        Per channel, the marker the loader believes is in that channel and
        how that belief was determined: ``marker_id_source`` is ``inferred``
        (the loader read it from a filename or metadata convention),
        ``cohort_manifest`` (it rode in from a cohort-level binding
        declaration), or ``user_confirmed`` (an annotator picked or edited it
        explicitly).
    channel_layer_paths : tuple[Path, ...] | None
        One path-like key per channel (:func:`logical_channel_layer_paths`);
        derived from ``source_paths`` when not given.
    overlay_derived : bool
        True only when the channels came from splitting a rendered RGB
        overlay rather than a raw acquisition; only then can planes be
        missing (the empty colour planes). False means raw rather than
        unrecorded.
    source_plane_indices : tuple[int, ...] | None
        For a sample read out of one multi-plane file, the file plane behind
        each channel; ``None`` for a one-file-per-channel load.
    source_plane_count : int | None
        How many planes that file holds, which makes the number dropped
        unambiguous even when the last plane is the empty one; ``None`` for
        a one-file-per-channel load.
    channel_names : tuple[str | None, ...] | None
        The name the file's own metadata gives each channel (an OME-TIFF's
        ``Channel/@Name``), ``None`` where it gives none. Kept apart from the
        stain so a channel whose name names no known stain is still shown
        under the name the microscope wrote. ``None`` for a file kind that
        names no channels.
    pixel_size_unavailable : CiliaScopeError | None
        Why the files' pixel-size metadata cannot be read, with code
        ``PIXEL_SIZE_UNAVAILABLE``; ``None`` when it can be.

    Raises
    ------
    ValueError
        If ``layer_names`` or ``display_marker_ids`` does not have one entry
        per channel.

    Notes
    -----
    ``calibration`` is ``None`` when *every* channel of the on-disk file set
    lacks pixel-size metadata in a form this loader can parse, and when the
    channel files do not state one pixel size (two values further apart
    than their rounding, or a value only some state): no value is chosen
    among them, and what each states is read beside the image
    (:func:`ciliascope.io.calibration.pixel_size_probes.pixel_size_stated_by_channel`).
    It is ``None`` as well when the files' pixel-size metadata cannot be
    read at all (resolution tags with unequal X and Y sizes or no unit of
    length, a damaged Keyence block, a malformed acquisition sidecar beside
    a file that states nothing itself); ``pixel_size_unavailable`` then says
    why, in the words a folder run leaves the image out with
    (:func:`ciliascope.io.calibration.image_pixel_size.pixel_size_unavailable`).
    Such an image can still be read and shown: it is measured only at a
    value a person enters for it. When ``calibration`` is ``None``, the
    widget surfaces a warning and prompts the annotator to set the value
    from a small catalog of documented typical pixel sizes before export.
    """

    channel_stack: np.ndarray
    layer_names: tuple[str, ...]
    display_marker_ids: tuple[str | None, ...]
    calibration: PixelSizeCalibration | None
    source_paths: tuple[Path, ...]
    sample_id_suggestion: str
    channels: SampleChannels
    channel_layer_paths: tuple[Path, ...] | None = None
    overlay_derived: bool = False
    source_plane_indices: tuple[int, ...] | None = None
    source_plane_count: int | None = None
    channel_names: tuple[str | None, ...] | None = None
    pixel_size_unavailable: CiliaScopeError | None = None

    def __post_init__(self) -> None:
        channel_count = int(self.channel_stack.shape[0])
        if len(self.layer_names) != channel_count:
            raise ValueError(
                f"{len(self.layer_names)} layer names for {channel_count} channels"
            )
        if len(self.display_marker_ids) != channel_count:
            raise ValueError(
                f"{len(self.display_marker_ids)} display markers for "
                f"{channel_count} channels"
            )
        if self.channel_layer_paths is None:
            object.__setattr__(
                self,
                "channel_layer_paths",
                logical_channel_layer_paths(
                    tuple(self.source_paths),
                    image_layer_count=channel_count,
                    source_plane_indices=self.source_plane_indices,
                ),
            )

    @property
    def channel_count(self) -> int:
        """The number of channels read."""
        return int(self.channel_stack.shape[0])


@dataclass(frozen=True)
class SampleMetadata:
    """Loader-side metadata for a path set, populated without reading pixel data.

    Returned by ``SampleLoader.metadata`` for the ``ciliascope io probe``
    subcommand and any consumer that needs format and calibration before
    committing to a full pixel load. ``metadata`` and ``read`` agree on
    ``loader_id``, ``container_format``, ``source_paths`` ordering,
    ``sample_id_suggestion``, ``channels``, and ``calibration``;
    ``metadata`` omits the pixel stack and layer names that
    :class:`SampleRead` carries because no pixel arrays are materialised.

    Attributes
    ----------
    loader_id : str
        The loader that read the files.
    container_format : str
        The on-disk container family (``tiff``, ``ome-tiff``,
        ``packed-channel-tiff``), named independently of the loader registry
        entry.
    source_paths : tuple[Path, ...]
        The physical source files.
    sample_id_suggestion : str
        The sample id the loader proposes.
    channels : SampleChannels
        As in :class:`SampleRead`.
    calibration : PixelSizeCalibration | None
        ``None`` when every channel lacks pixel-size metadata, and when the
        channel files do not state one pixel size, as :class:`SampleRead` of
        the same files has it.
    image_shapes : tuple[tuple[int, ...], ...]
        Per-channel image shape, read from TIFF headers.
    dtypes : tuple[str, ...]
        Per-channel dtype, read from TIFF headers.
    pixel_size_unavailable : CiliaScopeError | None
        Why the files' pixel-size metadata cannot be read, as
        :attr:`SampleRead.pixel_size_unavailable` says it. Only the channel
        files' loader sets it, when asked not to refuse such files
        (``refuse_unreadable_pixel_size=False``); every other metadata read
        raises for them instead.
    """

    loader_id: str
    container_format: str
    source_paths: tuple[Path, ...]
    sample_id_suggestion: str
    channels: SampleChannels
    calibration: PixelSizeCalibration | None
    image_shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]
    pixel_size_unavailable: CiliaScopeError | None = None


@runtime_checkable
class SampleLoader(Protocol):
    """A loader that recognises one file layout and reads samples from it.

    Attributes
    ----------
    loader_id : str
        The loader's registry id.
    """

    loader_id: str

    def can_load(self, paths: tuple[Path, ...]) -> bool:
        """Whether ``paths`` are in this loader's layout."""
        ...

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        """Read the sample's pixels and metadata."""
        ...

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        """Read the sample's format and calibration without its pixels."""
        ...


def stains_read_by_picked_convention(
    picked: ChannelConvention | None,
    source_paths: Sequence[Path],
) -> tuple[tuple[str | None, ...], str] | None:
    """The stains a convention a person picked reads in ``source_paths``.

    Parameters
    ----------
    picked : ChannelConvention | None
        The convention a person picked; ``None`` for none.
    source_paths : Sequence[Path]
        The image's channel files, in channel order.

    Returns
    -------
    tuple[tuple[str | None, ...], str] | None
        The stain of each file
        (:func:`~ciliascope.io.source.channel_conventions.read_convention_stains`;
        ``None`` for an unnamed channel) with the source those markers carry
        (:func:`~ciliascope.io.source.channel_conventions.convention_marker_source`).
        ``None`` when nothing is picked or none of its rules names a stain in
        these files.

    Notes
    -----
    Whether the convention fits is decided before stains are read: a
    built-in layout can fit even when all its measurement stains are left
    unnamed because a channel file has no stain rule.
    """

    if picked is None:
        return None
    filenames = tuple(Path(path).name for path in source_paths)
    if not any(match_convention(picked, filenames)):
        return None
    return read_convention_stains(picked, filenames), convention_marker_source(picked)


class ChannelSiblingTiffLoader:
    """Load a multichannel sample exported as channel-suffixed TIFF siblings.

    The on-disk layout is one TIFF per channel, named under one registered
    channel-sibling convention such as Leica ``--C00`` / ``_ch00`` or the
    Keyence BZ-X cilia-annotation ``_CH001`` convention. The loader finds the
    convention whose sibling pattern matches a file when it reads it; two
    that both match raise ``CONVENTION_PATTERN_AMBIGUOUS``. Auto-discovered
    sibling sets include every channel that matches the convention's sibling
    suffix; indices without a marker rule are retained as
    ``unknown-stain`` channels. When a built-in layout has a channel file
    with no stain rule, its positional measurement stains are also left
    unnamed. Files are ordered by the numeric suffix, stacked
    on a leading channel axis, and checked for shape consistency across every
    channel. Channel files that do not state one pixel size give the image
    none (:func:`~ciliascope.io.calibration.image_pixel_size.files_calibration`).

    A convention the user defined has no sibling suffix, only the text that
    marks each channel. Under it, the siblings of a file are the TIFFs in its
    folder whose names, once the channel text is cut out, leave the same
    image name (:func:`~ciliascope.io.source.channel_conventions.field_key`).
    Those channels are ordered by the rule that names their marker, and each
    carries that marker.

    Parameters
    ----------
    channel_conventions : tuple[ChannelConvention, ...] | None
        The conventions to pair files with: those with a sibling pattern,
        and the user-defined text conventions. The registered
        channel-sibling conventions, and no text conventions, when ``None``.
    picked_convention : ChannelConvention | None
        The convention a person picked for the files. When its rules name at
        least one of them, the stains are the ones it reads; when they name
        none, it does not fit the files and the stains are those of the
        convention that paired them. :meth:`convention_in_force` says which
        of the two read the files.
    """

    loader_id = "channel-sibling-tiff"

    def __init__(
        self,
        *,
        channel_conventions: tuple[ChannelConvention, ...] | None = None,
        picked_convention: ChannelConvention | None = None,
    ) -> None:
        self._channel_conventions = channel_conventions
        self._picked_convention = picked_convention

    def _registered_conventions(self) -> tuple[ChannelConvention, ...]:
        if self._channel_conventions is None:
            return _registered_conventions()
        return tuple(
            convention
            for convention in self._channel_conventions
            if convention.sibling_pattern is not None
        )

    def _text_conventions(self) -> tuple[ChannelConvention, ...]:
        """User-defined conventions that name channels by text alone."""
        if self._channel_conventions is None:
            return ()
        return tuple(
            convention
            for convention in self._channel_conventions
            if not convention.builtin
            and convention.sibling_pattern is None
            and convention.fov_separator is None
            and convention.rules
        )

    def can_load(
        self,
        paths: tuple[Path, ...],
        *,
        header_facts: TiffHeaderFacts | None = None,
    ) -> bool:
        """Whether ``paths`` are channel files of one image, or one such file.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The files.
        header_facts : TiffHeaderFacts | None
            Those of a single path, when the caller has read them already.

        Returns
        -------
        bool
            False for no paths, and for any OME-TIFF whose header declares
            several channels: that is a whole field, not one channel,
            whatever its name says. Otherwise whether a convention pairs the
            one file with siblings, or reads the several files as one
            image's channel stack.

        Raises
        ------
        CiliaScopeError
            With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions
            claim a file.
        """
        paths = tuple(Path(p) for p in paths)
        if len(paths) == 0:
            return False
        if any(
            ome_file_holds_several_channels(
                path, header_facts=header_facts if len(paths) == 1 else None
            )
            for path in paths
        ):
            return False
        if len(paths) == 1:
            return (
                self._resolve_siblings(paths[0]) is not None
                or self._text_siblings(paths[0]) is not None
            )
        return self._is_channel_stack(paths) or self._text_stack(paths) is not None

    def convention_for(self, path: Path) -> ChannelConvention | None:
        """The convention that pairs ``path`` with its sibling channels."""
        convention = self._convention_or_none(Path(path), self._registered_conventions())
        if convention is not None:
            return convention
        found = self._text_siblings(Path(path))
        return None if found is None else found[0]

    def convention_in_force(self, paths: tuple[Path, ...]) -> ChannelConvention | None:
        """The convention whose stains :meth:`read` gives the files of ``paths``.

        The picked convention when it names at least one of the image's
        channel files, otherwise the convention that paired them.
        """
        paths = tuple(Path(p) for p in paths)
        text_read = self._text_read(paths)
        if text_read is not None:
            pairing, ordered = text_read
        else:
            ordered = (
                self._ordered_stack_from_one(paths[0])
                if len(paths) == 1
                else self._ordered_stack_from_many(paths)
            )
            pairing = self._convention_or_none(
                ordered[0], self._registered_conventions()
            )
        if self._picked_reading(ordered, pairing) is not None:
            return self._picked_convention
        return pairing

    def _picked_reading(
        self,
        ordered: tuple[Path, ...],
        pairing: ChannelConvention | None,
    ) -> tuple[tuple[str | None, ...], str] | None:
        """The picked convention's stains for ``ordered``, when it reads them
        and is not the convention that paired them already."""
        picked = self._picked_convention
        if picked is None or (pairing is not None and picked.name == pairing.name):
            return None
        return stains_read_by_picked_convention(picked, ordered)

    def _text_siblings(
        self, path: Path
    ) -> tuple[ChannelConvention, tuple[Path, ...]] | None:
        """The text convention reading ``path`` and its image's channel files.

        Exactly one user convention may read the file; two that both do
        raise ``CONVENTION_PATTERN_AMBIGUOUS``, as overlapping sibling
        conventions do.
        """
        found: list[tuple[ChannelConvention, tuple[Path, ...]]] = []
        for convention in self._text_conventions():
            key = field_key(path.stem, convention)
            if key is None:
                continue
            siblings = [
                candidate
                for candidate in path.parent.iterdir()
                if candidate.is_file()
                and candidate.suffix == path.suffix
                and (sibling_key := field_key(candidate.stem, convention)) is not None
                and sibling_key[0] == key[0]
            ]
            found.append((convention, self._ordered_by_rule(convention, siblings)))
        if not found:
            return None
        if len(found) > 1:
            raise_convention_pattern_ambiguous(
                path=path, candidates=[convention for convention, _ in found]
            )
        return found[0]

    def _text_stack(
        self, paths: tuple[Path, ...]
    ) -> tuple[ChannelConvention, tuple[Path, ...]] | None:
        """Files opened together that one text convention reads as one image."""
        if len({p.parent for p in paths}) != 1:
            return None
        for convention in self._text_conventions():
            keys = [field_key(p.stem, convention) for p in paths]
            if any(key is None for key in keys):
                continue
            if len({key[0] for key in keys}) != 1:
                continue
            # Two files of one image may not carry one stain; channels whose
            # stain is named per image carry none, so any number may sit
            # beside each other.
            stains = [key[1] for key in keys if key[1] is not None]
            if len(set(stains)) != len(stains):
                continue
            return convention, self._ordered_by_rule(convention, list(paths))
        return None

    @staticmethod
    def _ordered_by_rule(
        convention: ChannelConvention, paths: list[Path]
    ) -> tuple[Path, ...]:
        # Channels stack in the order of the first rule naming each file's
        # stain, or, for a channel whose stain is named per image, of the
        # rule that matched it.
        order: dict[str, int] = {}
        for index, rule in enumerate(convention.rules):
            if rule.names_stain:
                order.setdefault(rule.marker_id, index)
        last = len(convention.rules)

        def _rank(path: Path) -> tuple[int, str]:
            key = field_key(path.stem, convention)
            if key is None:
                return last, path.name
            if key[1] is not None:
                return order.get(key[1], last), path.name
            rule = find_matching_rule(path.stem, convention)
            return (last if rule is None else convention.rules.index(rule)), path.name

        return tuple(sorted(paths, key=_rank))

    @staticmethod
    def _convention_or_none(
        path: Path,
        registry: tuple[ChannelConvention, ...] | None = None,
    ) -> ChannelConvention | None:
        """Return the registered convention for ``path`` or ``None``.

        Catches only :class:`NoMatchingConvention`, the case where no
        registered convention claims the path's stem, which is a valid
        "this loader does not apply" signal for the loader-registry's
        ``can_load`` predicate path. ``CONVENTION_PATTERN_AMBIGUOUS``
        is a different shape: it indicates a curation error in the
        registry itself (two registered conventions claim the same
        stem). That diagnostic must propagate so the user sees the
        actionable typed error rather than the loader silently
        declining to claim the file.
        """

        try:
            return _resolve_convention_for(path, registry=registry)
        except NoMatchingConvention:
            return None

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        """Read the image's channel files, with what they state about its pixel size.

        Parameters
        ----------
        paths : tuple[Path, ...]
            One channel file, whose siblings are found beside it, or the
            image's channel files.

        Returns
        -------
        SampleRead
            The channels stacked in convention order, with their stains and
            the calibration. Pixel-size metadata that cannot be read does not
            refuse the read: the image is read with no calibration and the
            reason (:attr:`SampleRead.pixel_size_unavailable`), as its folder
            reads it (:func:`read_fov_group`). :meth:`metadata` raises for
            it, so a probe of the files reports the defect.

        Raises
        ------
        InputRefusal
            If no sibling channel files are found for a single path, the
            several paths are not one image's channel stack, or the channel
            files do not all have the same shape.
        CiliaScopeError
            With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions
            claim a file, and for a file that cannot be read as an image
            (:func:`~ciliascope.io.calibration.image_pixel_size.files_calibration`).
        """

        ordered, pixel_size, channel_marker_ids, stem, marker_source = (
            self._resolve_and_validate(paths)
        )

        arrays = [tifffile.imread(str(p)) for p in ordered]
        shapes = {a.shape for a in arrays}
        if len(shapes) != 1:
            raise InputRefusal(
                _channel_sizes_differ(
                    [(p, a.shape) for p, a in zip(ordered, arrays, strict=True)]
                )
            )

        layer_names = tuple(
            channel_layer_name(
                stem,
                p,
                role,
                channel_conventions=self._registered_conventions(),
            )
            for p, role in zip(ordered, channel_marker_ids, strict=True)
        )
        return SampleRead(
            channel_stack=np.stack(arrays, axis=0),
            layer_names=layer_names,
            display_marker_ids=channel_marker_ids,
            calibration=pixel_size.calibration,
            source_paths=ordered,
            sample_id_suggestion=stem,
            channels=channels_from_marker_ids(
                channel_marker_ids,
                marker_id_source=marker_source,
                unnamed_source="inferred",
            ),
            pixel_size_unavailable=pixel_size.unavailable,
        )

    def metadata(
        self, paths: tuple[Path, ...], *, refuse_unreadable_pixel_size: bool = True
    ) -> SampleMetadata:
        """The channel files' layout and calibration, read without their pixels.

        Parameters
        ----------
        paths : tuple[Path, ...]
            As in :meth:`read`.
        refuse_unreadable_pixel_size : bool
            When true, pixel-size metadata that cannot be read raises what
            reading it raised, so a probe of the files reports the defect.
            When false the files are described as :meth:`read` reads them:
            no calibration, and the reason in
            :attr:`SampleMetadata.pixel_size_unavailable`. The dock takes up
            channel files already open in napari that way.

        Returns
        -------
        SampleMetadata
            The layout, stains and calibration, with each channel's shape
            and dtype from the first page of its TIFF.

        Raises
        ------
        InputRefusal
            If the files are not one image's channel files, as in
            :meth:`read`, or their header shapes differ.
        CiliaScopeError
            With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions
            claim a file, and for a file that cannot be read as an image.
        Exception
            With ``refuse_unreadable_pixel_size``, whatever reading pixel-size
            metadata that cannot be read raised
            (:attr:`~ciliascope.io.calibration.image_pixel_size.FilesCalibration.unreadable`).
        """

        ordered, pixel_size, channel_marker_ids, stem, marker_source = (
            self._resolve_and_validate(paths)
        )
        if refuse_unreadable_pixel_size and pixel_size.unreadable is not None:
            raise pixel_size.unreadable

        # Read shapes and dtypes from TIFF headers without loading pixel
        # arrays. The cross-channel header-shape consistency check mirrors
        # the array-shape check in ``read``; a probe consumer that
        # disagrees with a later ``read`` because of header-vs-array drift
        # is a real bug the loader should surface here.
        header_shapes: list[tuple[int, ...]] = []
        header_dtypes: list[str] = []
        for path in ordered:
            with tifffile.TiffFile(str(path)) as tif:
                page = tif.pages[0]
                header_shapes.append(tuple(page.shape))
                header_dtypes.append(str(page.dtype))
        unique = set(header_shapes)
        if len(unique) != 1:
            raise InputRefusal(
                _channel_sizes_differ(list(zip(ordered, header_shapes, strict=True)))
            )

        return SampleMetadata(
            loader_id=self.loader_id,
            container_format="tiff",
            source_paths=ordered,
            sample_id_suggestion=stem,
            channels=channels_from_marker_ids(
                channel_marker_ids,
                marker_id_source=marker_source,
                unnamed_source="inferred",
            ),
            calibration=pixel_size.calibration,
            image_shapes=tuple(header_shapes),
            dtypes=tuple(header_dtypes),
            pixel_size_unavailable=pixel_size.unavailable,
        )

    def _resolve_and_validate(
        self, paths: tuple[Path, ...]
    ) -> tuple[
        tuple[Path, ...],
        FilesCalibration,
        tuple[str | None, ...],
        str,
        str,
    ]:
        """Resolve the channel ordering, the image's calibration and the channel roles.

        Shared by ``read`` and ``metadata`` so the partial-metadata,
        calibration-mismatch, and channel-role rules are applied in
        exactly one place. Returns the ordered path tuple, the pixel size
        the channel files give the image, or none and why
        (:func:`~ciliascope.io.calibration.image_pixel_size.files_calibration`),
        the per-channel role tuple
        (entries are ``None`` for channels with no stain read, including
        measurement stains omitted when a built-in layout has a channel file
        with no stain rule), the stem used as the
        sample-id suggestion, and how those markers were determined
        (:func:`~ciliascope.io.source.channel_conventions.convention_marker_source`
        of the convention that read the files). A picked convention that
        names at least one of the files supplies the roles and their source.
        """

        paths = tuple(Path(p) for p in paths)
        text_read = self._text_read(paths)
        if text_read is not None:
            convention, ordered = text_read
        elif len(paths) == 1:
            ordered = self._ordered_stack_from_one(paths[0])
        else:
            ordered = self._ordered_stack_from_many(paths)

        pixel_size = files_calibration(
            ordered, channel_conventions=tuple(self._registered_conventions())
        )

        if text_read is not None:
            keys = [field_key(path.stem, convention) for path in ordered]
            stem = keys[0][0] or ordered[0].stem
            channel_marker_ids = read_convention_stains(
                convention,
                tuple(path.name for path in ordered),
                allow_duplicate_stains=True,
            )
            marker_source = convention_marker_source(convention)
            picked = self._picked_reading(ordered, convention)
            if picked is not None:
                channel_marker_ids, marker_source = picked
            return ordered, pixel_size, channel_marker_ids, stem, marker_source
        stem = self._strip_channel_suffix(ordered[0].stem)
        sibling_convention = self._convention_or_none(
            ordered[0], self._registered_conventions()
        )
        channel_marker_ids = (
            (None,) * len(ordered)
            if sibling_convention is None
            else read_convention_stains(
                sibling_convention, tuple(path.name for path in ordered)
            )
        )
        marker_source = (
            "inferred"
            if sibling_convention is None
            else convention_marker_source(sibling_convention)
        )
        picked = self._picked_reading(ordered, sibling_convention)
        if picked is not None:
            channel_marker_ids, marker_source = picked
        return ordered, pixel_size, channel_marker_ids, stem, marker_source

    def _text_read(
        self, paths: tuple[Path, ...]
    ) -> tuple[ChannelConvention, tuple[Path, ...]] | None:
        """The text convention and channel order for ``paths``, when no
        sibling-suffix convention reads them."""
        if len(paths) == 1:
            if self._resolve_siblings(paths[0]) is not None:
                return None
            return self._text_siblings(paths[0])
        if self._is_channel_stack(paths):
            return None
        return self._text_stack(paths)

    def _channel_index(self, stem: str) -> int | None:
        for convention in self._registered_conventions():
            index = _channel_index_for(convention, stem)
            if index is not None:
                return index
        return None

    def _strip_channel_suffix(self, stem: str) -> str:
        for convention in self._registered_conventions():
            stripped = _strip_sibling_suffix(convention, stem)
            if stripped is not None:
                return stripped
        return stem

    def _is_channel_stack(self, paths: tuple[Path, ...]) -> bool:
        if not paths:
            return False
        parents = {p.parent for p in paths}
        if len(parents) != 1:
            return False
        # Require every path in the set to match the SAME convention.
        conventions: list[ChannelConvention | None] = []
        registry = self._registered_conventions()
        for p in paths:
            conventions.append(self._convention_or_none(p, registry))
        if any(c is None for c in conventions):
            return False
        names = {c.name for c in conventions if c is not None}
        if len(names) != 1:
            return False
        stems = {self._strip_channel_suffix(p.stem) for p in paths}
        if len(stems) != 1:
            return False
        indices = [self._channel_index(p.stem) for p in paths]
        if any(idx is None for idx in indices):
            return False
        return len(set(indices)) == len(indices)

    def _resolve_siblings(self, path: Path) -> tuple[Path, ...] | None:
        convention = self._convention_or_none(path, self._registered_conventions())
        if convention is None:
            return None
        stem_core = self._strip_channel_suffix(path.stem)
        siblings = _resolve_siblings_under(convention, path, stem_core)
        if not siblings:
            return None
        return tuple(siblings)

    def _ordered_stack_from_one(self, path: Path) -> tuple[Path, ...]:
        siblings = self._resolve_siblings(path)
        if siblings is None:
            raise InputRefusal(f"no channel sibling TIFFs found for {path.name}")
        return siblings

    def _ordered_stack_from_many(self, paths: tuple[Path, ...]) -> tuple[Path, ...]:
        if not self._is_channel_stack(paths):
            names = ", ".join(p.name for p in paths)
            raise InputRefusal(f"not a channel sibling TIFF stack: {names}")
        return tuple(sorted(paths, key=lambda p: self._channel_index(p.stem) or -1))


class LeicaPairLoader(ChannelSiblingTiffLoader):
    """Channel-sibling loader restricted to the Leica conventions."""

    loader_id = "leica-pair"

    def _text_conventions(self) -> tuple[ChannelConvention, ...]:
        return ()

    def _registered_conventions(self) -> tuple[ChannelConvention, ...]:
        return tuple(
            convention
            for convention in super()._registered_conventions()
            if convention.vendor == "leica"
        )


_REGISTRY: list[SampleLoader] = []


def register_sample_loader(loader: SampleLoader) -> None:
    """Add ``loader`` to the end of the registry :func:`find_loader_for` searches.

    Parameters
    ----------
    loader : SampleLoader
        The loader; earlier registrations are asked first.

    Raises
    ------
    ValueError
        If a loader with the same ``loader_id`` is already registered.
    """
    if any(existing.loader_id == loader.loader_id for existing in _REGISTRY):
        raise ValueError(f"sample loader {loader.loader_id!r} is already registered")
    _REGISTRY.append(loader)


def find_loader_for(
    paths: tuple[Path, ...],
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
    header_facts_for: Callable[[], TiffHeaderFacts | None] | None = None,
) -> SampleLoader | None:
    """The first registered loader that claims ``paths``.

    Parameters
    ----------
    paths : tuple[Path, ...]
        The files to open.
    channel_conventions : tuple[ChannelConvention, ...] | None
        The channel-naming conventions in force. When given, each registered
        channel-sibling, Leica, OME-TIFF, packed-channel and single-plane
        loader is asked as a fresh instance built with them; ``None`` asks the
        registered instances as they are.
    header_facts_for : Callable[[], TiffHeaderFacts | None] | None
        Reads the header facts of a single path. Called at most once, and
        only when a loader that takes header facts is asked about one path;
        those loaders skip the path when it returns ``None``.

    Returns
    -------
    SampleLoader | None
        The loader, in registration order; ``None`` when none claims the
        paths.
    """
    facts_cell: list[TiffHeaderFacts | None] = []

    def _facts() -> TiffHeaderFacts | None:
        if not facts_cell:
            facts_cell.append(header_facts_for())
        return facts_cell[0]

    for loader in _REGISTRY:
        candidate = loader
        if channel_conventions is not None:
            if isinstance(loader, LeicaPairLoader):
                candidate = LeicaPairLoader(channel_conventions=channel_conventions)
            elif isinstance(loader, ChannelSiblingTiffLoader):
                candidate = ChannelSiblingTiffLoader(
                    channel_conventions=channel_conventions
                )
            elif isinstance(loader, GenericOmeTiffLoader):
                candidate = GenericOmeTiffLoader(
                    channel_conventions=channel_conventions
                )
            elif isinstance(loader, PackedChannelTiffLoader):
                candidate = PackedChannelTiffLoader(
                    channel_conventions=channel_conventions
                )
            elif isinstance(loader, SinglePlaneTiffLoader):
                candidate = SinglePlaneTiffLoader(
                    channel_conventions=channel_conventions
                )
        if (
            header_facts_for is not None
            and len(paths) == 1
            and isinstance(candidate, ChannelSiblingTiffLoader)
            and _is_ome_named(paths[0])
        ):
            if candidate.can_load(paths, header_facts=_facts()):
                return candidate
            continue
        takes_facts = (
            header_facts_for is not None
            and len(paths) == 1
            and isinstance(
                candidate,
                (GenericOmeTiffLoader, PackedChannelTiffLoader, SinglePlaneTiffLoader),
            )
        )
        if takes_facts:
            header_facts = _facts()
            if header_facts is None:
                continue
            if candidate.can_load(paths, header_facts=header_facts):
                return candidate
        elif candidate.can_load(paths):
            return candidate
    return None


class UnsupportedVendorFormatError(CiliaScopeError):
    """Raised on a load attempt against an unconverted vendor file."""


_VENDOR_FORMAT_NAMES: dict[str, str] = {
    ".nd2": "Nikon ND2",
    ".oib": "Olympus OIB",
    ".oif": "Olympus OIF",
    ".czi": "Zeiss CZI",
    ".lif": "Leica LIF",
    ".lsm": "Zeiss LSM",
}


class VendorFormatRefusalLoader:
    """Refuses vendor formats with an explicit "convert to OME-TIFF" hint.

    It claims a single Nikon ND2, Olympus OIB or OIF, Zeiss CZI or LSM, or
    Leica LIF file, and :meth:`read` and :meth:`metadata` raise
    :class:`UnsupportedVendorFormatError` (code ``LOADER_NOT_RECOGNIZED``)
    naming the format and the conversion through Fiji's Bio-Formats export,
    so the annotator sees why a file they meant to open does not open rather
    than the loader registry declining it without a word.
    """

    loader_id = "vendor-format-refusal"

    def can_load(self, paths: tuple[Path, ...]) -> bool:
        if len(paths) != 1:
            return False
        suffix = Path(paths[0]).suffix.lower()
        return suffix in _VENDOR_FORMAT_NAMES

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        self._refuse(paths)

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        self._refuse(paths)

    @staticmethod
    def _refuse(paths: tuple[Path, ...]) -> NoReturn:
        path = Path(paths[0])
        format_name = _VENDOR_FORMAT_NAMES.get(path.suffix.lower(), path.suffix)
        raise UnsupportedVendorFormatError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                f"{format_name} files are not supported directly. "
                f"Convert {path.name} to OME-TIFF (Fiji → Bio-Formats → "
                "Export As OME-TIFF) and reload the .ome.tif file."
            ),
            context={"path": str(path), "format": format_name},
        )


class OmeZarrRefusalLoader:
    """Refuses OME-Zarr directories with a typed conversion error.

    It claims a single path ending in ``.zarr`` or a directory holding a
    ``.zgroup`` file, and :meth:`read` and :meth:`metadata` raise
    :class:`UnsupportedVendorFormatError` (code ``LOADER_NOT_RECOGNIZED``)
    naming the export to OME-TIFF.
    """

    loader_id = "ome-zarr-refusal"

    def can_load(self, paths: tuple[Path, ...]) -> bool:
        if len(paths) != 1:
            return False
        path = Path(paths[0])
        if path.suffix.lower() == ".zarr":
            return True
        if path.is_dir() and (path / ".zgroup").exists():
            return True
        return False

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        self._refuse(paths)

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        self._refuse(paths)

    @staticmethod
    def _refuse(paths: tuple[Path, ...]) -> NoReturn:
        path = Path(paths[0])
        raise UnsupportedVendorFormatError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                "OME-Zarr stores are not supported by the annotator yet. "
                f"Export {path.name} to OME-TIFF (Fiji → Bio-Formats → "
                "Export As OME-TIFF) and reload the .ome.tif file."
            ),
            context={"path": str(path), "format": "OME-Zarr"},
        )


def read_tiff_header_facts(
    path: str | Path, *, file_reads: PixelSizeFileReads | None = None,
    open_file: tifffile.TiffFile | None = None,
) -> TiffHeaderFacts | None:
    """TIFF shape, axes and OME declarations, without reading image pixels.

    Parameters
    ----------
    path : str | Path
        The TIFF.
    file_reads : PixelSizeFileReads | None
        Shares the header with calibration readers.
    open_file : tifffile.TiffFile | None
        A TIFF already held open, read without opening it again.

    Returns
    -------
    TiffHeaderFacts | None
        The facts; ``None`` for a header that cannot be read.

    Raises
    ------
    PermissionError
        If the file cannot be opened for lack of permission.
    """

    if file_reads is not None:
        return file_reads.reading(path, open_file=open_file).header_facts()
    return _read_tiff_header_facts(path, open_file=open_file)


def _is_ome_named(path: Path) -> bool:
    """Whether ``path`` is named as an OME-TIFF (``*.ome.tif`` / ``*.ome.tiff``)."""
    return Path(path).stem.lower().endswith(".ome")


def ome_file_holds_several_channels(
    path: Path, *, header_facts: TiffHeaderFacts | None = None
) -> bool:
    """Whether an OME-TIFF's header declares more than one channel.

    Parameters
    ----------
    path : Path
        The file.
    header_facts : TiffHeaderFacts | None
        Its header facts when already read; otherwise only the header is
        read.

    Returns
    -------
    bool
        True when the file is named as an OME-TIFF and its OME-XML declares
        more than one channel. False for any other name, without opening the
        file, so grouping plain channel TIFFs by name opens none of them, and
        False when the header cannot be read or declares no channel count.

    Notes
    -----
    A file named like one channel of an image (``Image001_ch00.ome.tif``)
    is that channel when its OME-XML declares one (``SizeC="1"``), and is a
    whole field when it declares several.
    """

    path = Path(path)
    if not _is_ome_named(path):
        return False
    facts = header_facts if header_facts is not None else read_tiff_header_facts(path)
    if facts is None or facts.ome_channel_count is None:
        return False
    return facts.ome_channel_count > 1


class GenericOmeTiffLoader:
    """Load a single multichannel OME-TIFF with pixel-size and channel names.

    The loader reads the OME-XML metadata block tifffile exposes as
    :attr:`tifffile.TiffFile.ome_metadata` and resolves each channel's
    ``Channel/@Name`` against the marker library
    (:func:`ciliascope.knowledge.markers.resolve_marker_id`) to map the name to a
    canonical ``marker_id``.

    The image is read whatever its channel names say. A channel whose name
    names a known stain carries that stain, read from the file's metadata
    (``inferred``). A channel with no name, or with a name that names no
    known stain, takes the stain ``folder_plane_stains`` gives its plane
    (``cohort_manifest``), and is an ``unknown-stain`` channel when that
    gives none. :attr:`SampleRead.channel_names` keeps the file's own name
    for every channel, so a channel without a stain can still be told apart
    by the name the microscope wrote.

    The loader claims a single ``.tif`` / ``.tiff`` file that carries an
    OME-XML block, whatever its channel names say (:meth:`can_load`).
    Multi-file channel-suffixed sibling layouts are handled by the
    higher-priority :class:`ChannelSiblingTiffLoader` which registers first.

    Parameters
    ----------
    channel_conventions : tuple[ChannelConvention, ...] | None
        The channel-naming conventions; ``None`` for the registered ones.
    folder_plane_stains : Mapping[int, str] | None
        The stain the folder gives each plane index, for planes whose own
        name names no known stain.
    """

    loader_id = "ome-tiff-generic"

    def __init__(
        self,
        *,
        channel_conventions: tuple[ChannelConvention, ...] | None = None,
        folder_plane_stains: Mapping[int, str] | None = None,
    ) -> None:
        self._channel_conventions = channel_conventions
        self._folder_plane_stains = dict(folder_plane_stains or {})

    def can_load(
        self,
        paths: tuple[Path, ...],
        *,
        header_facts: TiffHeaderFacts | None = None,
    ) -> bool:
        """Whether ``paths`` is one existing TIFF that carries OME-XML.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The files.
        header_facts : TiffHeaderFacts | None
            The file's header facts when already read; otherwise the file is
            opened.

        Returns
        -------
        bool
            False for more than one path, a suffix other than ``.tif`` /
            ``.tiff``, a path that is not an existing file, a file a
            channel-naming convention names as one channel unless its OME
            header declares several, and a file that is not a readable TIFF.

        Raises
        ------
        PermissionError
            If the file cannot be opened for lack of permission.
        CiliaScopeError
            With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions
            claim the file.
        """
        if len(paths) != 1:
            return False
        path = Path(paths[0])
        suffix = path.suffix.lower()
        if suffix not in (".tif", ".tiff"):
            return False
        if not path.exists() or not path.is_file():
            return False
        # The channel-sibling loader takes the files a registered
        # channel-suffix convention names, so refuse those here and the
        # registry's first-match order produces the sibling-file path. An
        # OME-TIFF so named whose header declares several channels is a whole
        # field all the same, and the sibling loaders refuse it.
        try:
            convention = _resolve_convention_for(
                path,
                registry=self._channel_conventions,
            )
        except NoMatchingConvention:
            convention = None
        if convention is not None and not ome_file_holds_several_channels(
            path, header_facts=header_facts
        ):
            return False
        if header_facts is not None:
            return header_facts.has_ome_metadata
        try:
            with tifffile.TiffFile(str(path)) as tif:
                return bool(tif.ome_metadata)
        except _NOT_A_READABLE_TIFF:
            return False
        except OSError as err:
            if isinstance(err, PermissionError):
                raise
            return False

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        """Read the file's planes, with what its metadata states about its pixel size.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The one OME-TIFF; only the first path is read.

        Returns
        -------
        SampleRead
            Every plane, channel axis first, with the file's own name for
            each channel and the stain read from it or given by the folder.
            Pixel-size metadata that cannot be read does not refuse the
            read: the image is read with no calibration and the reason
            (:attr:`SampleRead.pixel_size_unavailable`). :meth:`metadata`
            raises for it, so a probe of the file reports the defect.
        """

        path, stack, channel_names, pixel_size, stem = self._read_and_resolve(paths)
        channels = self._channels_for_planes(channel_names)
        marker_ids = tuple(
            None
            if assignment.marker_id == UNKNOWN_STAIN_MARKER_ID
            else assignment.marker_id
            for assignment in channels.assignments
        )
        layer_names = tuple(
            f"{stem} C{i:02d}" + (f" ({role})" if role else "")
            for i, role in enumerate(marker_ids)
        )

        return SampleRead(
            channel_stack=stack,
            layer_names=layer_names,
            display_marker_ids=marker_ids,
            calibration=pixel_size.calibration,
            source_paths=(path,),
            sample_id_suggestion=stem,
            channels=channels,
            source_plane_indices=tuple(range(int(stack.shape[0]))),
            source_plane_count=int(stack.shape[0]),
            channel_names=channel_names,
            pixel_size_unavailable=pixel_size.unavailable,
        )

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        """The file's layout and calibration, as :meth:`read` finds them.

        Parameters
        ----------
        paths : tuple[Path, ...]
            As in :meth:`read`.

        Returns
        -------
        SampleMetadata
            The layout, stains and calibration, read without the pixels.

        Raises
        ------
        Exception
            Whatever reading pixel-size metadata that cannot be read raised,
            where :meth:`read` reads the file with no calibration, so a probe
            of the file reports the defect.
        """
        path, stack, channel_names, pixel_size, stem = self._read_and_resolve(
            paths, load_pixels=False,
        )
        if pixel_size.unreadable is not None:
            raise pixel_size.unreadable
        calibration = pixel_size.calibration
        channels = self._channels_for_planes(channel_names)
        return SampleMetadata(
            loader_id=self.loader_id,
            container_format="ome-tiff",
            source_paths=(path,),
            sample_id_suggestion=stem,
            channels=channels,
            calibration=calibration,
            image_shapes=tuple(tuple(stack[i].shape) for i in range(stack.shape[0])),
            dtypes=tuple(str(stack.dtype) for _ in range(stack.shape[0])),
        )

    def _channels_for_planes(
        self, channel_names: tuple[str | None, ...]
    ) -> SampleChannels:
        """The stain of each plane, from the name the file states for it.

        ``channel_names`` holds one entry per plane (:func:`_ome_planes`).
        A plane's stain is the one its own channel name names, else the one
        the folder's plane stains give it, else none. The source says which:
        ``inferred`` for a stain read from the name (and for a plane with no
        stain), ``cohort_manifest`` for one the folder gave.
        """

        stains = ome_plane_stains(
            _marker_ids_for_channel_names(channel_names), self._folder_plane_stains
        )
        channels = channels_from_marker_ids(
            stains.marker_ids,
            display_names=channel_names,
            source_plane_indices=tuple(range(len(channel_names))),
        )
        return SampleChannels(
            assignments=tuple(
                replace(
                    assignment,
                    marker_id_source=(
                        "cohort_manifest"
                        if stains.from_binding[assignment.index]
                        and stains.marker_ids[assignment.index]
                        else "inferred"
                    ),
                )
                for assignment in channels.assignments
            )
        )

    def _read_and_resolve(
        self,
        paths: tuple[Path, ...],
        *,
        load_pixels: bool = True,
    ) -> tuple[Path, np.ndarray, tuple[str | None, ...], FilesCalibration, str]:
        """The file's planes, channel axis first, with the name stated for each.

        The planes are split and named by :func:`_ome_planes`, the one
        reading of an OME-TIFF's planes, so the opened image, the names
        :func:`ome_tiff_planes` reports and a folder plan count the same
        planes in the same order.
        """

        path = Path(paths[0])
        with tifffile.TiffFile(str(path)) as tif:
            ome_xml = tif.ome_metadata
            series = tif.series[0]
            axes = str(series.axes)
            if load_pixels:
                stack = np.asarray(series.asarray())
            else:
                # Shape/dtype probe only. A memmap would keep its own file
                # handle open past the TiffFile close, blocking a later delete
                # or rename of the sample on Windows. Read shape and dtype from
                # the series metadata and return a zero-storage placeholder of
                # that shape, which is all the metadata builder reads.
                stack = np.broadcast_to(
                    np.zeros((), dtype=series.dtype), tuple(series.shape)
                )
            # The pixel size is resolved as for every other kind of field:
            # the file's own OME-XML or tags, then a sidecar or
            # sample_metadata.yaml beside it, compared with one another and
            # held to the accepted range. Reading the OME block alone would
            # let this loader report a value the other entry points would
            # question or refuse.
            pixel_size = files_calibration(
                (path,),
                channel_conventions=self._channel_conventions,
                first_file=tif,
            )
        normalized, channel_names, _not_channels = _ome_planes(
            ome_xml, stack, axes, name=path.name
        )
        stem = path.stem
        if stem.lower().endswith(".ome"):
            stem = stem[: -len(".ome")]
        return path, normalized, channel_names, pixel_size, stem


class PackedChannelTiffLoader:
    """Load a single plain TIFF whose channels are packed into one array.

    Targets RGB-overlay exports and other non-OME multichannel TIFFs that no
    channel-suffix convention matches. Each file is one field of view; channels
    are the array's channel or colour planes. A raw channel stack keeps every
    declared channel, an all-zero one included; a rendered RGB overlay drops
    its empty colour planes, which were never channels. The
    :class:`GenericOmeTiffLoader` registers earlier and claims OME-tagged
    files, so a non-OME multichannel file falls through to this loader.

    A file is claimed only when the TIFF's own series axes declare exactly one
    channel or colour-sample axis and no z, time or unlabelled page axis longer
    than one: an RGB overlay (axes ``YXS``), a CYX stack written with axes
    metadata, or an ImageJ hyperstack with ``channels=N``. A bare stack of
    pages could equally be z-planes or time points, so it is refused (see
    :meth:`refusal_reason`) instead of being labelled as channels. Only an RGB
    overlay is flagged ``overlay_derived``, and the Channels group then states
    the overlay origin so the interpretation is visible before measurement.
    """

    loader_id = "packed-channel-tiff"
    container_format = "packed-channel-tiff"

    def __init__(
        self,
        *,
        channel_conventions: tuple[ChannelConvention, ...] | None = None,
    ) -> None:
        self._channel_conventions = channel_conventions

    def can_load(
        self,
        paths: tuple[Path, ...],
        *,
        header_facts: TiffHeaderFacts | None = None,
    ) -> bool:
        """Whether ``paths`` is one plain TIFF with a single declared channel axis.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The files.
        header_facts : TiffHeaderFacts | None
            The file's header facts when already read; otherwise the header
            is read.

        Returns
        -------
        bool
            False for more than one path, a suffix other than ``.tif`` /
            ``.tiff``, a path that is not an existing file, a header that
            cannot be read, a file carrying OME-XML, a file a channel-naming
            convention names, and a primary series without exactly one
            channel or colour-sample axis.

        Raises
        ------
        PermissionError
            If the file cannot be opened for lack of permission.
        CiliaScopeError
            With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions
            claim the file.
        """
        if len(paths) != 1:
            return False
        path = Path(paths[0])
        if path.suffix.lower() not in (".tif", ".tiff"):
            return False
        if not path.exists() or not path.is_file():
            return False
        # OME-TIFF is a raw acquisition format with declared axes and channel
        # metadata. It belongs to GenericOmeTiffLoader even when its page shape
        # resembles an RGB overlay. Folder probing calls can_load directly, so
        # this guard must agree with registry priority rather than relying on it.
        if header_facts is None:
            header_facts = read_tiff_header_facts(path)
            if header_facts is None:
                return False
        if header_facts.has_ome_metadata:
            return False
        # A file that matches a channel-suffix convention is one channel of a
        # multi-file sample; the channels-as-files path owns it, not this one.
        try:
            convention = _resolve_convention_for(
                path,
                registry=self._channel_conventions,
            )
        except NoMatchingConvention:
            convention = None
        if convention is not None:
            return False
        layout = self._series_layout(path, header_facts)
        return layout is not None and layout.channel_axis is not None

    @staticmethod
    def _series_layout(path: Path, header_facts: TiffHeaderFacts):
        """Channel layout of the primary series, from header facts only.

        Reading the series axes without decoding pixels keeps both this gate
        and the folder-level uniformity check
        (``TreeClassification.folder_uniformly``) cheap enough to inspect
        every file in a folder rather than guessing from a sample.
        """
        if header_facts.series_shape is None:
            return None
        shape, axes = squeeze_series_layout(
            header_facts.series_shape, header_facts.series_axes
        )
        return packed_channel_layout(shape, axes, name=path.name)

    def refusal_reason(self, paths: tuple[Path, ...]) -> str | None:
        """Why a non-OME multi-plane TIFF was not accepted as packed channels.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The files a loader was sought for.

        Returns
        -------
        str | None
            The reason, for a single non-OME TIFF of several planes whose
            axes do not declare one channel axis, or which holds several
            separate single-plane images. ``None`` when the path is not such
            a file (several paths, not a TIFF, OME, a single plane, or
            actually accepted), so callers can add the explanation to a "no
            loader recognizes this" refusal only when it applies.
        """
        if len(paths) != 1:
            return None
        path = Path(paths[0])
        if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
            return None
        facts = read_tiff_header_facts(path)
        if facts is None or facts.has_ome_metadata:
            return None
        if facts.series_shape is None:
            return None
        squeezed_shape, _ = squeeze_series_layout(
            facts.series_shape, facts.series_axes
        )
        if len(squeezed_shape) < 3:
            if facts.series_count > 1:
                # Images appended to one file without shared metadata are
                # stored as separate series; only the first would be read.
                return (
                    f"{path.name} holds {facts.series_count} separate images "
                    "with no metadata saying how they relate, so they could be "
                    "channels, z-slices, time points or unrelated fields. "
                    "Re-save the field with a channel axis (an OME-TIFF with "
                    "axes CYX, or an ImageJ hyperstack with channels=N), or "
                    "save each channel as its own file."
                )
            return None
        return self._series_layout(path, facts).refusal

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        """Read the file's kept planes, with what it states about its pixel size.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The one TIFF; only the first path is read.

        Returns
        -------
        SampleRead
            Every plane of a raw channel stack, or the planes of a colour
            overlay that carry signal, with no stains: the file names none
            and no convention matched, so the folder's stains or a per-file
            choice name them later. Pixel-size metadata that cannot be read
            does not refuse the read: the image is read with no calibration
            and the reason (:attr:`SampleRead.pixel_size_unavailable`).
            :meth:`metadata` raises for it, so a probe of the file reports
            the defect.

        Raises
        ------
        CiliaScopeError
            With code ``LOADER_NOT_RECOGNIZED`` when the file's planes cannot
            be read as packed channels, or every plane is identically zero.
        """

        path, channel_first, pixel_size, kept, overlay, stem = self._read(paths)
        # Markers are unknown at read time: the file carries no channel names
        # and no convention matched. The declared per-cohort mapping or a
        # per-file override resolves them downstream.
        channels = channels_from_marker_ids(
            (None,) * len(kept),
            source_plane_indices=tuple(kept),
        )
        return SampleRead(
            channel_stack=np.stack([channel_first[i] for i in kept], axis=0),
            layer_names=tuple(f"{stem} C{i:02d}" for i in kept),
            display_marker_ids=(None,) * len(kept),
            calibration=pixel_size.calibration,
            source_paths=(path,),
            sample_id_suggestion=stem,
            channels=channels,
            overlay_derived=overlay,
            source_plane_indices=tuple(kept),
            source_plane_count=int(channel_first.shape[0]),
            pixel_size_unavailable=pixel_size.unavailable,
        )

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        """The file's layout and calibration, as :meth:`read` finds them.

        Parameters
        ----------
        paths : tuple[Path, ...]
            As in :meth:`read`.

        Returns
        -------
        SampleMetadata
            The kept planes' shapes and dtype, with no stains and the
            calibration.

        Raises
        ------
        CiliaScopeError
            As :meth:`read` raises.
        Exception
            Whatever reading pixel-size metadata that cannot be read raised,
            where :meth:`read` reads the file with no calibration, so a probe
            of the file reports the defect.
        """
        path, channel_first, pixel_size, kept, _overlay, stem = self._read(paths)
        if pixel_size.unreadable is not None:
            raise pixel_size.unreadable
        calibration = pixel_size.calibration
        return SampleMetadata(
            loader_id=self.loader_id,
            container_format=self.container_format,
            source_paths=(path,),
            sample_id_suggestion=stem,
            channels=channels_from_marker_ids(
                (None,) * len(kept),
                source_plane_indices=tuple(kept),
            ),
            calibration=calibration,
            image_shapes=tuple(tuple(channel_first[i].shape) for i in kept),
            dtypes=tuple(str(channel_first.dtype) for _ in kept),
        )

    def _read(
        self, paths: tuple[Path, ...]
    ) -> tuple[Path, np.ndarray, FilesCalibration, tuple[int, ...], bool, str]:
        """Read page 0, split to channel-first, and choose the kept planes.

        Shared by :meth:`read` and :meth:`metadata` so both surfaces split
        the same planes and report the same channel count. Every plane of a
        raw channel stack is kept; a colour overlay keeps the planes that
        carry signal (:func:`kept_plane_indices`). A file whose
        planes are all identically zero carries no signal to load; rather
        than hand downstream code an empty stack, this raises a typed
        ``LOADER_NOT_RECOGNIZED`` error naming the file.

        The pixel size is resolved as for every other loader
        (:func:`~ciliascope.io.calibration.image_pixel_size.files_calibration`),
        after the pixels are read: a conflict among its sources leaves it
        unresolved, and metadata that cannot be read leaves it unresolved
        with the reason, which says what is wrong with the metadata rather
        than with the pixels.
        """

        path = Path(paths[0])
        try:
            planes = read_packed_planes(path)
        except ValueError as err:
            # A refusal of the file's layout already names the file and
            # says what to do; any other reading failure is told in words.
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
                message=(
                    str(err)
                    if isinstance(err, InputRefusal)
                    else f"{path.name} cannot be read as a packed multichannel image."
                ),
                context={"path": str(path)},
            ) from err
        channel_first = planes.channel_first
        pixel_size = files_calibration((path,), channel_conventions=None)
        if not live_plane_indices(channel_first):
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
                message=(
                    f"{path.name} has no non-empty channel planes; every "
                    "colour plane is identically zero, so there is nothing "
                    "to load."
                ),
                context={"path": str(path)},
            )
        kept = kept_plane_indices(channel_first, colour_overlay=planes.colour_overlay)
        return path, channel_first, pixel_size, kept, planes.colour_overlay, path.stem


class SinglePlaneTiffLoader:
    """Load one plain TIFF holding a single image plane as a one-channel image.

    Claims a non-OME TIFF whose primary series is one two-dimensional plane
    (length-one axes aside) and which no other loader takes: no channel
    convention pairs it with sibling channel files, and it carries no packed
    channel axis. Registered after every other TIFF loader, so a file a
    convention names keeps its convention's reading.

    Nothing in such a file says which stain it shows, so its one channel
    carries no marker and the user names it. Pixel size is resolved as for
    every other loader
    (:func:`~ciliascope.io.calibration.image_pixel_size.files_calibration`).
    """

    loader_id = "single-plane-tiff"
    container_format = "tiff"

    def __init__(
        self,
        *,
        channel_conventions: tuple[ChannelConvention, ...] | None = None,
    ) -> None:
        self._channel_conventions = channel_conventions

    def can_load(
        self,
        paths: tuple[Path, ...],
        *,
        header_facts: TiffHeaderFacts | None = None,
    ) -> bool:
        """Whether ``paths`` is one plain TIFF holding a single plane.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The files.
        header_facts : TiffHeaderFacts | None
            The file's header facts when already read; otherwise the header
            is read.

        Returns
        -------
        bool
            True for one ``.tif`` / ``.tiff`` file with no OME-XML and one
            series whose shape, with length-one axes dropped, is two
            dimensional. The registration order, not this test, keeps a file
            a convention names or a packed-channel file from this loader.

        Raises
        ------
        PermissionError
            If the file cannot be opened for lack of permission.
        """
        if len(paths) != 1:
            return False
        path = Path(paths[0])
        if path.suffix.lower() not in (".tif", ".tiff"):
            return False
        if not path.is_file():
            return False
        if header_facts is None:
            header_facts = read_tiff_header_facts(path)
            if header_facts is None:
                return False
        if header_facts.has_ome_metadata or header_facts.series_count != 1:
            return False
        if header_facts.series_shape is None:
            return False
        shape, _axes = squeeze_series_layout(
            header_facts.series_shape, header_facts.series_axes
        )
        return len(shape) == 2

    def read(self, paths: tuple[Path, ...]) -> SampleRead:
        """Read the plane, with what the file states about its pixel size.

        Parameters
        ----------
        paths : tuple[Path, ...]
            The one TIFF; only the first path is read.

        Returns
        -------
        SampleRead
            The plane as one unnamed channel. Pixel-size metadata that cannot
            be read does not refuse the read: the image is read with no
            calibration and the reason
            (:attr:`SampleRead.pixel_size_unavailable`). :meth:`metadata`
            raises for it, so a probe of the file reports the defect.
        """

        path = Path(paths[0])
        plane = read_image_plane(ImagePlaneSource(path))
        stem = path.stem
        pixel_size = self._pixel_size(path)
        return SampleRead(
            channel_stack=plane[np.newaxis, ...],
            layer_names=(f"{stem} C00",),
            display_marker_ids=(None,),
            calibration=pixel_size.calibration,
            source_paths=(path,),
            sample_id_suggestion=stem,
            channels=channels_from_marker_ids((None,)),
            pixel_size_unavailable=pixel_size.unavailable,
        )

    def metadata(self, paths: tuple[Path, ...]) -> SampleMetadata:
        """The file's layout and calibration, as :meth:`read` finds them.

        Parameters
        ----------
        paths : tuple[Path, ...]
            As in :meth:`read`.

        Returns
        -------
        SampleMetadata
            The plane's shape and dtype, one unnamed channel and the
            calibration.

        Raises
        ------
        Exception
            Whatever reading pixel-size metadata that cannot be read raised,
            where :meth:`read` reads the file with no calibration, so a probe
            of the file reports the defect.
        """
        path = Path(paths[0])
        shape, dtype = image_plane_facts(ImagePlaneSource(path))
        pixel_size = self._pixel_size(path)
        if pixel_size.unreadable is not None:
            raise pixel_size.unreadable
        return SampleMetadata(
            loader_id=self.loader_id,
            container_format=self.container_format,
            source_paths=(path,),
            sample_id_suggestion=path.stem,
            channels=channels_from_marker_ids((None,)),
            calibration=pixel_size.calibration,
            image_shapes=(tuple(shape),),
            dtypes=(str(dtype),),
        )

    def _pixel_size(self, path: Path) -> FilesCalibration:
        return files_calibration((path,), channel_conventions=self._channel_conventions)


def _parse_ome_channel_names(ome_xml: str | None) -> tuple[str | None, ...]:
    """Return the per-channel ``Name`` attributes from an OME-XML block.

    Returns an empty tuple when ``ome_xml`` is empty, when the XML
    cannot be parsed, or when the first ``<Pixels>`` element carries
    no ``<Channel>`` children. The OME schema allows ``Name`` to be
    absent on a per-channel basis; absent attributes become ``None``
    entries so the loader can distinguish "no names at all" from
    "named, but with one channel left unlabeled".
    """

    if not ome_xml:
        return ()
    from xml.etree import ElementTree as ET

    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return ()
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"
    pixels = root.find(f".//{ns}Pixels")
    if pixels is None:
        return ()
    channels = pixels.findall(f"{ns}Channel")
    if not channels:
        return ()
    return tuple(channel.attrib.get("Name") for channel in channels)


def _ome_channel_names_for_planes(
    channel_names: tuple[str | None, ...], physical_plane_count: int
) -> tuple[str | None, ...]:
    """Align OME Channel names with the physical planes a user can select.

    RGB-style OME uses one ``Channel`` with ``SamplesPerPixel=3``. That single
    XML row cannot name all three independently, so retain its name for plane 0
    and expose the remaining planes as unnamed rather than presenting only one
    choice for a three-plane image.
    """

    if len(channel_names) == physical_plane_count:
        return channel_names
    return tuple(
        channel_names[index] if index < len(channel_names) else None
        for index in range(physical_plane_count)
    )


def _ome_planes(
    ome_xml: str | None, stack: np.ndarray, axes: str | None, *, name: str
) -> tuple[np.ndarray, tuple[str | None, ...], str | None]:
    """Split the primary series of an OME-TIFF into its planes, and name each.

    The one reading of an OME-TIFF's planes: the opened image
    (:class:`GenericOmeTiffLoader`), the names and count a folder plan and
    the Load images tab ask for (:func:`ome_tiff_planes`) all come from
    here, so a channel position means the same plane to each of them.

    The planes lie along the axis the file declares as its channel or
    colour-sample axis, decided by
    :func:`~ciliascope.io.source.image_planes.packed_channel_layout`, which
    is also what splits the file when a run reads one plane of it
    (:func:`~ciliascope.io.source.image_planes.read_image_plane`). A file
    that declares no such axis, or other axes beside it (z-slices, time
    points), is still split so that it opens, along the axis
    :func:`_normalize_to_channel_first` picks; a run cannot read its planes
    as channels, and the third value is the sentence saying why. The same
    holds for a file whose OME block lists several channels while its TIFF
    layout holds another number of planes: it opens split as the OME block
    says. The sentence is ``None`` for a file with one channel axis that
    agrees with its OME block, and for a single plane.

    Returns the planes with the plane axis first, the name the file states
    for each plane (``None`` where it states none), and that sentence.
    """

    stated = _parse_ome_channel_names(ome_xml)
    shape, squeezed_axes = squeeze_series_layout(tuple(stack.shape), axes)
    layout = packed_channel_layout(shape, squeezed_axes, name=name)
    not_channels: str | None = None
    if layout.channel_axis is not None:
        planes = np.moveaxis(np.squeeze(stack), layout.channel_axis, 0)
        _require_two_dimensional_planes(Path(name), tuple(planes.shape[1:]))
        if len(stated) > 1 and int(planes.shape[0]) != len(stated):
            # The OME block lists several channels and the TIFF layout holds a
            # different number of planes along its channel or sample axis (a
            # writer stores a stack four pixels wide as four samples per
            # pixel). The file opens split as its OME block says; which
            # reading a run would be given is not settled, so no run reads it.
            tiff_planes = int(planes.shape[0])
            planes = _normalize_to_channel_first(stack, len(stated))
            not_channels = (
                f"{name} lists {len(stated)} channels in its OME block and "
                f"holds {tiff_planes} planes in its TIFF layout, so its planes "
                "cannot be read as channels."
            )
    else:
        planes = _normalize_to_channel_first(stack, len(stated))
        if int(planes.shape[0]) > 1:
            not_channels = layout.refusal
    return planes, _ome_channel_names_for_planes(stated, int(planes.shape[0])), not_channels


@dataclass(frozen=True)
class OmeTiffPlanes:
    """The image planes of one OME-TIFF, as everything that reads the file counts them.

    Attributes
    ----------
    names : tuple[str | None, ...]
        The name the file states for each plane, in plane order, ``None``
        where it states none; its length is the number of planes.
    not_channels : str | None
        ``None`` when the planes are the channels of one field of view, and
        otherwise the sentence saying why they are not (a stack of z-slices
        or time points): such a file opens, and a folder run does not read
        it.
    """

    names: tuple[str | None, ...]
    not_channels: str | None = None


def ome_tiff_planes(
    path: str | Path, *, file_reads: PixelSizeFileReads | None = None
) -> OmeTiffPlanes:
    """The planes of an OME-TIFF: the name stated for each, and whether they are channels.

    Parameters
    ----------
    path : str | Path
        The OME-TIFF.
    file_reads : PixelSizeFileReads | None
        Shares the header with the folder plan's calibration and loader
        resolution.

    Returns
    -------
    OmeTiffPlanes
        The planes in the order :class:`GenericOmeTiffLoader` opens them, so
        a position here is the position of the channel in the opened image
        and of the plane a folder run reads.

    Notes
    -----
    Only the header is read. Without ``file_reads`` a file is read once and
    again only after its modification time or size changes: listing the
    images of a folder that state the same channel names asks for every
    file's names each time it is shown.
    """

    path = Path(path)
    if file_reads is not None:
        def planes() -> OmeTiffPlanes:
            reading = file_reads.reading(path)
            shape, axes, dtype = reading.series_layout()
            placeholder = np.broadcast_to(np.zeros((), dtype=dtype), shape)
            _planes, names, not_channels = _ome_planes(
                reading.ome_xml(), placeholder, axes, name=path.name
            )
            return OmeTiffPlanes(names=names, not_channels=not_channels)
        return file_reads.derived(path, "ome_planes", planes)
    stat = path.stat()
    return _ome_tiff_planes_as_of(str(path), stat.st_mtime_ns, stat.st_size)


def ome_tiff_plane_count(path: str | Path) -> int:
    """The number of image planes of an OME-TIFF (:func:`ome_tiff_planes`)."""

    return len(ome_tiff_planes(path).names)


def ome_tiff_channel_names(
    path: str | Path, *, file_reads: PixelSizeFileReads | None = None
) -> tuple[str | None, ...]:
    """The name an OME-TIFF states for each of its image planes, in plane order.

    Parameters
    ----------
    path : str | Path
        The OME-TIFF.
    file_reads : PixelSizeFileReads | None
        As in :func:`ome_tiff_planes`.

    Returns
    -------
    tuple[str | None, ...]
        One name per plane, ``None`` for a plane the file gives no name.
    """

    return ome_tiff_planes(path, file_reads=file_reads).names


@lru_cache(maxsize=8192)
def _ome_tiff_planes_as_of(path: str, _modified_ns: int, _size: int) -> OmeTiffPlanes:
    with tifffile.TiffFile(path) as tif:
        ome_xml = tif.ome_metadata
        series = tif.series[0]
        axes = str(series.axes)
        placeholder = np.broadcast_to(
            np.zeros((), dtype=series.dtype), tuple(series.shape)
        )
    _planes, names, not_channels = _ome_planes(
        ome_xml, placeholder, axes, name=Path(path).name
    )
    return OmeTiffPlanes(names=names, not_channels=not_channels)


@dataclass(frozen=True)
class OmePlaneStains:
    """The stain of each physical plane of one OME-TIFF, and where it came from.

    Attributes
    ----------
    marker_ids : tuple[str | None, ...]
        The stain of each plane, ``None`` where neither the file nor the
        folder binding names one.
    from_binding : tuple[bool, ...]
        Entry ``i`` is true when plane ``i``'s own OME channel name did not
        name a known stain, so the plane's stain (or its absence) is the
        folder binding's rather than the file's.
    """

    marker_ids: tuple[str | None, ...]
    from_binding: tuple[bool, ...]


def ome_plane_stains(
    file_marker_ids: Sequence[str | None],
    folder_binding: Mapping[int, str],
) -> OmePlaneStains:
    """Combine an OME-TIFF's own channel stains with its folder's plane binding.

    Parameters
    ----------
    file_marker_ids : Sequence[str | None]
        Per physical plane, the stain the file's own OME channel name
        resolves to (``None`` for a blank or unrecognised name; the
        ``unknown-stain`` marker counts as none).
    folder_binding : Mapping[int, str]
        The stain per plane index a person confirmed on one file of the
        folder.

    Returns
    -------
    OmePlaneStains
        Each plane's stain and whether it came from the binding.

    Notes
    -----
    Fields of one folder need not share a channel order, so a name that
    resolves to a stain decides its plane; the binding speaks only for a
    plane whose name does not. A folder of files that all say "Ch1, Ch2"
    therefore reuses the one confirmation, while files that say "DAPI,
    ARL13B" and "ARL13B, DAPI" each keep their own order.
    """

    marker_ids: list[str | None] = []
    from_binding: list[bool] = []
    for index, own in enumerate(file_marker_ids):
        if own and own != UNKNOWN_STAIN_MARKER_ID:
            marker_ids.append(own)
            from_binding.append(False)
        else:
            marker_ids.append(folder_binding.get(index))
            from_binding.append(True)
    return OmePlaneStains(tuple(marker_ids), tuple(from_binding))


def packed_channel_signature(path: Path, source_plane_count: int) -> str:
    """A stable key identifying a packed-overlay dataset for a declared mapping.

    Parameters
    ----------
    path : Path
        One TIFF of the dataset.
    source_plane_count : int
        The TIFF's physical source-plane count.

    Returns
    -------
    str
        ``<resolved folder, POSIX form>:source-plane-count=<n>``.

    Raises
    ------
    ValueError
        If ``source_plane_count`` is a bool or not positive.
    FileNotFoundError
        If the TIFF's folder does not exist.

    Notes
    -----
    Every field of one acquisition layout shares a channel-to-marker
    declaration even when a biological channel is entirely dark in one
    field. Distinct same-named folders never inherit one another's stain
    order; moving a folder deliberately asks for a fresh declaration. The
    stored binding itself is keyed by physical source-plane index; signal
    presence must never renumber or invalidate a scientist's channel choice.
    Finding a folder's images applies the declaration without asking, so the key is
    the acquisition's identity rather than a basename-only convenience key.
    """
    if isinstance(source_plane_count, bool) or int(source_plane_count) <= 0:
        raise ValueError("source_plane_count must be a positive integer")
    folder = Path(path).parent.resolve(strict=True).as_posix()
    return f"{folder}:source-plane-count={int(source_plane_count)}"


def packed_source_plane_bindings(
    stored: Mapping[int | str, str],
    *,
    live_source_planes: Sequence[int] = (),
    channels: SampleChannels | None = None,
) -> dict[int, str]:
    """Channel identity per physical source plane of a packed TIFF.

    Parameters
    ----------
    stored : Mapping[int | str, str]
        The saved declaration for the dataset, keyed by source plane.
    live_source_planes : Sequence[int]
        Entry ``i`` names the source plane behind channel index ``i`` of
        ``channels``. A produced package stores its image channels in role
        order (nucleus, cilium), which can differ from the packed TIFF's
        source-plane order.
    channels : SampleChannels | None
        The channels' current identities; ``None`` returns ``stored`` alone.

    Returns
    -------
    dict[int, str]
        The stain per source plane. Identities assigned in ``channels`` are
        translated back to source planes and take precedence over the stored
        ones; a partial declaration therefore still names exactly which
        identity is missing. A channel of unknown stain, or whose index has
        no entry in ``live_source_planes``, binds nothing.
    """

    bindings = {int(source_plane): marker_id for source_plane, marker_id in stored.items()}
    if channels is None:
        return bindings
    for assignment in channels.assignments:
        index = int(assignment.index)
        marker_id = assignment.marker_id
        if not 0 <= index < len(live_source_planes):
            continue
        if not marker_id or marker_id == UNKNOWN_STAIN_MARKER_ID:
            continue
        bindings[int(live_source_planes[index])] = str(marker_id)
    return bindings


def _normalize_to_channel_first(
    stack: np.ndarray,
    channel_count: int,
) -> np.ndarray:
    """Reshape a TIFF array so the channel axis is leading.

    ``tifffile.asarray()`` returns the array with the axes ordered the
    way they appear in the OME-XML's ``DimensionOrder``. For multichannel
    OME-TIFF that almost always means ``(C, Y, X)`` already, but a few
    writers emit ``(Y, X, C)`` or include a singleton ``Z`` / ``T`` axis.
    Squeeze the singleton axes, then move the size-``channel_count`` axis
    to the front. A single-channel file becomes ``(1, Y, X)``.
    """

    arr = np.squeeze(stack)
    if arr.ndim == 2:
        return arr[np.newaxis, ...]
    if arr.ndim == 3:
        if arr.shape[0] == channel_count:
            return arr
        if arr.shape[-1] == channel_count:
            return np.moveaxis(arr, -1, 0)
        # Channel count unknown (no OME channels parsed); assume the
        # smallest axis is the channel dimension when it is plausibly so.
        smallest_axis = int(np.argmin(arr.shape))
        if arr.shape[smallest_axis] <= 8:
            return np.moveaxis(arr, smallest_axis, 0)
        return arr[np.newaxis, ...]
    raise InputRefusal(
        f"The OME-TIFF holds {shape_words(arr.shape)}, which is neither one "
        "image plane nor one stack of channel planes."
    )


register_sample_loader(LeicaPairLoader())
register_sample_loader(ChannelSiblingTiffLoader())
register_sample_loader(GenericOmeTiffLoader())
register_sample_loader(PackedChannelTiffLoader())
register_sample_loader(SinglePlaneTiffLoader())
register_sample_loader(VendorFormatRefusalLoader())
register_sample_loader(OmeZarrRefusalLoader())


def resolve_channel_sibling_tiffs(
    path: Path,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
) -> tuple[Path, ...] | None:
    """Return the ordered channel-sibling TIFF set for a dropped TIFF, if any."""
    return ChannelSiblingTiffLoader(
        channel_conventions=channel_conventions
    )._resolve_siblings(Path(path))


def channel_layer_name(
    sample_stem: str,
    channel_path: Path,
    role: str | None,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
) -> str:
    """Format the napari layer name for one channel of a sample.

    Parameters
    ----------
    sample_stem : str
        The image name.
    channel_path : Path
        The channel's file.
    role : str | None
        The channel's stain, appended when set.
    channel_conventions : tuple[ChannelConvention, ...] | None
        The conventions to read the channel index under; ``None`` for the
        registered ones.

    Returns
    -------
    str
        ``"<sample_stem> C<NN>"``, the channel index parsed from the path's
        stem under the matching convention, plus a trailing ``" (<role>)"``
        when ``role`` is set, so a mis-inferred role is visible in the layer
        panel without opening the loader dock. When no convention matches
        the stem, or it gives no channel index, the channel's basename
        replaces the ``"<sample_stem> C<NN>"`` portion so an unmapped channel
        still carries an identifiable name. When ``sample_stem`` is empty the
        indexed name is just ``"C<NN>"``.

    Raises
    ------
    CiliaScopeError
        With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions claim
        the path; naming resolves the convention as reading does, so reading
        and display cannot disagree.
    """

    channel_index: int | None = None
    try:
        convention = _resolve_convention_for(
            channel_path,
            registry=channel_conventions,
        )
    except NoMatchingConvention:
        convention = None
    if convention is not None:
        channel_index = _channel_index_for(convention, channel_path.stem)
    if channel_index is None:
        rendered = channel_path.name
    elif sample_stem:
        rendered = f"{sample_stem} C{channel_index:02d}"
    else:
        rendered = f"C{channel_index:02d}"
    if role:
        return f"{rendered} ({role})"
    return rendered


def _channel_sizes_differ(sized: list[tuple[Path, tuple[int, ...]]]) -> str:
    """The refusal of channel files of one image that differ in size.

    Names each file with its size in words, so the person sees which file
    is not like the others.
    """

    sizes = "; ".join(f"{path.name} is {shape_words(shape)}" for path, shape in sized)
    return (
        "The channel files of this image differ in size, so they cannot be "
        f"one image: {sizes}."
    )


def channel_sibling_marker_id_for(
    stem: str | Path,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
    sibling_paths: tuple[Path, ...] | None = None,
) -> str | None:
    """Read one channel's stain in the context of its image's channel files.

    Parameters
    ----------
    stem : str | Path
        The channel's file, or its bare stem. A bare stem has no folder to
        inspect and uses only its name.
    channel_conventions : tuple[ChannelConvention, ...] | None
        The conventions to read it under; ``None`` for the registered ones.
    sibling_paths : tuple[Path, ...] | None
        The image's channel files; a path discovers them on disk when this
        is ``None``.

    Returns
    -------
    str | None
        The stain the matching convention reads for the channel; ``None``
        when no convention matches or it names none.

    Raises
    ------
    CiliaScopeError
        With code ``CONVENTION_PATTERN_AMBIGUOUS`` when two conventions claim
        the name.
    """
    # A string is already a stem: dots within its image name are not a
    # file extension. Supply an extension only for the filename parser.
    path = Path(f"{stem}.tif") if isinstance(stem, str) else stem
    try:
        convention = _resolve_convention_for(path, registry=channel_conventions)
    except NoMatchingConvention:
        return None
    if sibling_paths is None:
        core = _strip_sibling_suffix(convention, path.stem)
        sibling_paths = (
            tuple(_resolve_siblings_under(convention, path, core))
            if isinstance(stem, Path) and path.parent.is_dir() and core is not None
            else ()
        )
    paths = tuple(dict.fromkeys((*sibling_paths, path)))
    markers = read_convention_stains(convention, tuple(p.name for p in paths))
    return markers[paths.index(path)]


def _read_tiff_channels(
    tiffs: list[Path],
    convention: ChannelConvention,
    sample_id_suggestion: str,
) -> SampleRead:
    """Shared reading body for folder and FOV-group paths.

    Channel files that do not state one pixel size give the image none of
    their own (:func:`read_fov_group`), and so does pixel-size metadata
    that cannot be read, whose reason the read carries
    (:attr:`SampleRead.pixel_size_unavailable`).
    """
    filenames = tuple(p.name for p in tiffs)
    channel_marker_ids = read_convention_stains(convention, filenames)

    pixel_size = files_calibration(tiffs, channel_conventions=(convention,))

    arrays = [tifffile.imread(str(p)) for p in tiffs]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise InputRefusal(
            _channel_sizes_differ([(p, a.shape) for p, a in zip(tiffs, arrays)])
        )

    layer_names = tuple(
        channel_layer_name(sample_id_suggestion, p, role)
        for p, role in zip(tiffs, channel_marker_ids, strict=True)
    )
    marker_id_source = convention_marker_source(convention)

    return SampleRead(
        channel_stack=np.stack(arrays, axis=0),
        layer_names=layer_names,
        display_marker_ids=tuple(channel_marker_ids),
        calibration=pixel_size.calibration,
        source_paths=tuple(tiffs),
        sample_id_suggestion=sample_id_suggestion,
        channels=channels_from_marker_ids(
            channel_marker_ids,
            marker_id_source=marker_id_source,
            unnamed_source="inferred",
        ),
        pixel_size_unavailable=pixel_size.unavailable,
    )


def read_fov_group(group: FovGroup, convention: ChannelConvention) -> SampleRead:
    """Read a single FOV group's TIFFs as one multichannel sample.

    Parameters
    ----------
    group : FovGroup
        The field's channel files, in the order they are stacked.
    convention : ChannelConvention
        The convention that reads their stains.

    Returns
    -------
    SampleRead
        The channels with their stains, named after ``group.prefix``.

    Raises
    ------
    InputRefusal
        If the channel files differ in shape.

    Notes
    -----
    Channel files that state different pixel sizes, or of which only some
    state one, give no one pixel size to measure at, so the image is read
    with no calibration, as an image whose files state none: it takes a
    value entered for it alone or for its folder, and what each channel
    file states is said beside it
    (:func:`ciliascope.io.calibration.pixel_size_probes.pixel_size_stated_by_channel`).
    Pixel-size metadata that cannot be read does not refuse the read
    either: the image is read with no calibration and the reason
    (:attr:`SampleRead.pixel_size_unavailable`), and is measured only at a
    value entered for it.
    """
    return _read_tiff_channels(list(group.paths), convention, group.prefix)


def read_single_file_fov_group(
    group: FovGroup,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
    declared_channel_bindings: dict[int, str] | None = None,
    resolved_loader_id: str | None = None,
) -> SampleRead:
    """Read one complete single-file field via the registry's chosen loader.

    Parameters
    ----------
    group : FovGroup
        The field; it must hold exactly one file.
    channel_conventions : tuple[ChannelConvention, ...] | None
        The channel-naming conventions in force.
    declared_channel_bindings : dict[int, str] | None
        The folder's stored plane binding; an OME-TIFF takes it only for
        planes whose own channel name names no known stain
        (:func:`ome_plane_stains`), so a file that names its own stains
        keeps them.
    resolved_loader_id : str | None
        The loader a folder survey chose for the file. It is used only when
        it is the OME-TIFF or packed-channel loader and it still claims the
        file, which may have been replaced since the survey; otherwise the
        registry is asked again (:func:`find_loader_for`).

    Returns
    -------
    SampleRead
        The field as the chosen loader reads it.

    Raises
    ------
    InputRefusal
        If the group holds more than one file, or no loader claims it.

    Notes
    -----
    Packed overlays and OME-TIFFs both have one physical file per field. The
    registry keeps their interpretation distinct while this helper provides
    the shared folder-navigation boundary.
    """
    if len(group.paths) != 1:
        raise InputRefusal(
            f"The field {group.prefix} is one packed multichannel file, but "
            f"{len(group.paths)} files carry its name."
        )
    path = group.paths[0]
    if resolved_loader_id == GenericOmeTiffLoader.loader_id:
        loader = GenericOmeTiffLoader(channel_conventions=channel_conventions)
    elif resolved_loader_id == PackedChannelTiffLoader.loader_id:
        loader = PackedChannelTiffLoader(
            channel_conventions=channel_conventions,
        )
    else:
        loader = None
    # A folder survey describes the file at scan time. Confirm that identity
    # before reusing it because an acquisition or export may replace the file.
    if loader is None or not loader.can_load((path,)):
        loader = find_loader_for((path,), channel_conventions=channel_conventions)
    if loader is None:
        raise InputRefusal(f"{path.name} is not an image CiliaSCOPE can open")
    if isinstance(loader, GenericOmeTiffLoader):
        loader = GenericOmeTiffLoader(
            channel_conventions=channel_conventions,
            folder_plane_stains=declared_channel_bindings,
        )
    return loader.read((path,))
