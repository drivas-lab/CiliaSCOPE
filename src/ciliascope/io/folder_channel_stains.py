"""The channel stains a person gave every image of a folder run with the same channel layout.

An acquisition writes every image of a folder with the same channel files:
a Leica export names them ``--C00`` to ``--C03`` for every position. A
person who has looked at one image can give its channel stains to every
image whose channel files are the same, instead of setting them image by
image. What is given is that image's whole layout as it stands: every
channel that carries a stain, whether the stain was read from a file name,
read from the file's metadata or named by a person, and every channel
declared not measured. The assignment is kept in
``folder_channel_stains.yaml`` in the folder run's directory, beside its
``fields/`` directory, once per channel layout (:func:`image_channel_texts`
defines a layout).

:func:`write_folder_channel_stains` holds the file's key-by-key
specification and the precedence of its stains;
:func:`read_folder_channel_stains` reads it back as
:class:`FolderChannelStains`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ciliascope.io.source.folder_survey import OME_MULTICHANNELS, channel_text
from ciliascope.io.source.loaders import ome_tiff_channel_names
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.knowledge.channels.input_bindings import is_cilium_stain
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml
from ciliascope.knowledge.declared_markers import (
    CARRIED_MARKERS_KEY,
    DeclaredMarkers,
    carried_marker_entries_payload,
    local_declared_markers,
    read_carried_marker_entries,
)
from ciliascope.knowledge.markers import MarkerLibraryEntry
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID, _MARKER_ID_PATTERN
from ciliascope.knowledge.types import ChannelConvention

FOLDER_CHANNEL_STAINS_NAME = "folder_channel_stains.yaml"

# How a stain the folder's assignment gives an image is recorded: the source
# of a stain declared for a whole folder rather than for one image.
FOLDER_CHANNEL_STAIN_SOURCE = "cohort_manifest"


@dataclass(frozen=True)
class ChannelLayout:
    """The channels an image consists of, as the texts that tell them apart.

    Attributes
    ----------
    convention : str
        Name of the convention the texts were read under.
    channel_texts : tuple[str, ...]
        The channel texts (:func:`image_channel_texts`), stored sorted so the
        layout does not depend on the order the files are listed in.

    Raises
    ------
    ValueError
        If there are fewer than two channels, a text repeats, or the
        convention name is empty.
    """

    convention: str
    channel_texts: tuple[str, ...]

    def __post_init__(self) -> None:
        texts = tuple(self.channel_texts)
        if len(texts) < 2:
            raise ValueError("a channel layout has at least two channels")
        if len(set(texts)) != len(texts):
            raise ValueError(f"a channel layout names each channel once, got {texts!r}")
        if not str(self.convention):
            raise ValueError("a channel layout names the convention it was read under")
        object.__setattr__(self, "channel_texts", tuple(sorted(texts)))


def file_channel_text(position: int, name: str) -> str:
    """The text that tells apart one named channel of an image held in a single file.

    Parameters
    ----------
    position : int
        The channel's position among the file's planes.
    name : str
        The name the file states for it; surrounding whitespace is dropped.

    Returns
    -------
    str
        ``<position>:<name>``, for example ``1:Ch2``. The position is part of
        the text because a file may state one name for two planes, and
        because the same names in another order are another acquisition.
    """

    return f"{int(position)}:{name.strip()}"


def image_channel_texts(
    paths: Sequence[str | Path], convention: ChannelConvention,
    *, file_reads: PixelSizeFileReads | None = None,
) -> tuple[str, ...] | None:
    """Return channel texts in file order for layouts that can share assignments. A
    single OME-TIFF needs a name for every plane. Prefix each name with its plane
    index.
    """

    if convention.name == OME_MULTICHANNELS.name:
        if len(paths) != 1:
            return None
        try:
            names = ome_tiff_channel_names(Path(paths[0]), file_reads=file_reads)
        except (OSError, ValueError, IndexError, KeyError):
            return None
        if len(names) < 2 or not all(name and name.strip() for name in names):
            return None
        return tuple(file_channel_text(index, name) for index, name in enumerate(names))
    if len(paths) < 2:
        return None
    texts = [channel_text(Path(path), convention) for path in paths]
    if any(text is None for text in texts) or len(set(texts)) != len(texts):
        return None
    return tuple(texts)  # type: ignore[arg-type]


def channel_layout(
    paths: Sequence[str | Path], convention: ChannelConvention,
    *, file_reads: PixelSizeFileReads | None = None,
) -> ChannelLayout | None:
    """The channel layout of the image whose files are ``paths``.

    Parameters
    ----------
    paths : Sequence[str | Path]
        The image's files.
    convention : ChannelConvention
        The convention the image's channels are read under.
    file_reads : PixelSizeFileReads | None
        Shared cache of file reads.

    Returns
    -------
    ChannelLayout | None
        The layout; ``None`` when the image has no channel texts
        (:func:`image_channel_texts`).
    """

    texts = image_channel_texts(paths, convention, file_reads=file_reads)
    if texts is None:
        return None
    return ChannelLayout(convention=convention.name, channel_texts=texts)


@dataclass(frozen=True)
class FolderChannelStains:
    """Folder-wide channel stain and role assignment for every image matching one
    ChannelLayout, keyed by channel text.

    Channels absent from both marker_ids and not_measured keep the stains read from
    their own files. Raises ValueError if any channel is outside the layout, a marker
    id is invalid or unknown-stain, a marker is assigned twice, or a channel is both
    not measured and either named or chosen as the cilium model channel.
    """

    layout: ChannelLayout
    marker_ids: Mapping[str, str] = field(default_factory=dict)
    not_measured: tuple[str, ...] = ()
    cilium_model_channel: str | None = None

    def __post_init__(self) -> None:
        texts = set(self.layout.channel_texts)
        for text, marker_id in self.marker_ids.items():
            if text not in texts:
                raise ValueError(f"channel {text!r} is not one of the layout's {sorted(texts)}")
            if (
                not isinstance(marker_id, str)
                or not _MARKER_ID_PATTERN.fullmatch(marker_id)
                or marker_id == UNKNOWN_STAIN_MARKER_ID
            ):
                raise ValueError(f"channel {text!r} names no marker: {marker_id!r}")
        for text in self.not_measured:
            if text not in texts:
                raise ValueError(f"channel {text!r} is not one of the layout's {sorted(texts)}")
            if text in self.marker_ids:
                raise ValueError(f"channel {text!r} is both named and declared not measured")
        if len(set(self.marker_ids.values())) != len(self.marker_ids):
            raise ValueError("a marker names one channel of an image")
        named = self.cilium_model_channel
        if named is not None:
            if named not in texts:
                raise ValueError(
                    f"channel {named!r} named as the one the cilium model reads is not "
                    f"one of the layout's {sorted(texts)}"
                )
            if named in self.not_measured:
                raise ValueError(
                    f"channel {named!r} is both named as the one the cilium model reads "
                    "and declared not measured"
                )
        object.__setattr__(self, "marker_ids", dict(sorted(self.marker_ids.items())))
        object.__setattr__(self, "not_measured", tuple(sorted(set(self.not_measured))))

    def is_empty(self) -> bool:
        """Whether the assignment names no stain, no channel not measured and no cilium model channel."""
        return not self.marker_ids and not self.not_measured and self.cilium_model_channel is None

    def cilium_model_channel_position(
        self, paths: Sequence[str | Path], convention: ChannelConvention,
        *, file_reads: PixelSizeFileReads | None = None,
    ) -> int | None:
        """The position in ``paths`` of the channel named as the one the cilium model reads.

        Parameters
        ----------
        paths : Sequence[str | Path]
            The image's files.
        convention : ChannelConvention
            The convention the image's channels are read under.
        file_reads : PixelSizeFileReads | None
            Shared cache of file reads.

        Returns
        -------
        int | None
            The channel position (of a file in ``paths``, or of a plane of
            the one file); ``None`` when no channel is named, and when the
            image's layout is not this one.
        """

        texts = self._texts_of_this_layout(paths, convention, file_reads=file_reads)
        if self.cilium_model_channel is None or texts is None:
            return None
        return texts.index(self.cilium_model_channel)

    def _texts_of_this_layout(
        self, paths: Sequence[str | Path], convention: ChannelConvention,
        *, file_reads: PixelSizeFileReads | None = None,
    ) -> tuple[str, ...] | None:
        """The image's channel texts in channel order, ``None`` when its layout is not this one."""

        texts = image_channel_texts(paths, convention, file_reads=file_reads)
        if texts is None or ChannelLayout(convention.name, texts) != self.layout:
            return None
        return texts

    def by_position(
        self, paths: Sequence[str | Path], convention: ChannelConvention,
        *, file_reads: PixelSizeFileReads | None = None,
    ) -> tuple[dict[int, str], tuple[int, ...]]:
        """The assignment for an image whose files are ``paths``, by channel position.

        Parameters
        ----------
        paths : Sequence[str | Path]
            The image's files.
        convention : ChannelConvention
            The convention the image's channels are read under.
        file_reads : PixelSizeFileReads | None
            Shared cache of file reads.

        Returns
        -------
        tuple[dict[int, str], tuple[int, ...]]
            The markers by the position of each channel (of each file in
            ``paths``, or of each plane of the one file), and the positions
            declared not measured. Both empty when the image's layout is not
            this one.
        """

        texts = self._texts_of_this_layout(paths, convention, file_reads=file_reads)
        if texts is None:
            return {}, ()
        markers: dict[int, str] = {}
        not_measured: list[int] = []
        for index, text in enumerate(texts):
            if text in self.marker_ids:
                markers[index] = self.marker_ids[text]
            elif text in self.not_measured:
                not_measured.append(index)
        return markers, tuple(not_measured)


def folder_channel_stains_from_positions(
    paths: Sequence[str | Path],
    convention: ChannelConvention,
    markers: Mapping[int, str],
    not_measured: Iterable[int],
    *,
    cilium_model_channel: int | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> FolderChannelStains:
    """Build a FolderChannelStains keyed by channel text from channel-position indices
    for paths under convention.

    Raises ValueError if paths define no shareable channel layout or if the resulting
    assignment fails FolderChannelStains validation.
    """

    texts = image_channel_texts(paths, convention, file_reads=file_reads)
    if texts is None:
        raise ValueError("these channel files have no channel layout to share with other images")
    return FolderChannelStains(
        layout=ChannelLayout(convention=convention.name, channel_texts=texts),
        marker_ids={texts[index]: marker_id for index, marker_id in markers.items()},
        not_measured=tuple(texts[index] for index in not_measured),
        cilium_model_channel=(
            None if cilium_model_channel is None else texts[cilium_model_channel]
        ),
    )


def folder_channel_stains_path(run_folder: str | Path) -> Path:
    """The path of the folder's channel stains record in a folder run's directory."""
    return Path(run_folder) / FOLDER_CHANNEL_STAINS_NAME


def read_folder_channel_stains(run_folder: str | Path) -> tuple[FolderChannelStains, ...]:
    """Read all per-layout channel stain assignments from folder_channel_stains.yaml in
    run_folder, skipping malformed layout entries and returning an empty tuple if the
    file or layouts list is absent.

    Raises CarriedMarkerDefinitionRefused if carried marker definitions under markers
    cannot be read, preventing named stains from being interpreted without their
    definitions.
    """

    path = folder_channel_stains_path(run_folder)
    payload = read_yaml_mapping_or_none(path)
    if payload is None:
        return ()
    read_carried_marker_entries(payload.get(CARRIED_MARKERS_KEY), source=_source(path))
    entries = payload.get("layouts")
    if not isinstance(entries, list):
        return ()
    assignments: list[FolderChannelStains] = []
    for entry in entries:
        try:
            assignments.append(_from_entry(entry))
        except (TypeError, ValueError):
            continue
    return tuple(assignments)


def read_folder_channel_stains_marker_entries(
    run_folder: str | Path,
) -> tuple[MarkerLibraryEntry, ...]:
    """The marker definitions the folder's channel stains carry, sorted by marker id.

    Parameters
    ----------
    run_folder : str | Path
        The folder run's output directory.

    Returns
    -------
    tuple[MarkerLibraryEntry, ...]
        The carried definitions; empty when there is no readable record or
        it names only built-in markers.

    Raises
    ------
    CarriedMarkerDefinitionRefused
        If the carried definitions cannot be read.
    """

    path = folder_channel_stains_path(run_folder)
    payload = read_yaml_mapping_or_none(path)
    if payload is None:
        return ()
    return read_carried_marker_entries(payload.get(CARRIED_MARKERS_KEY), source=_source(path))


def folder_channel_stains_scope(run_folder: str | Path) -> str:
    """How refusals name the folder's channel stains record."""

    return _source(folder_channel_stains_path(run_folder))


def _source(path: Path) -> str:
    return f"the folder's channel stains {path}"


def folder_channel_stains_for(
    assignments: Iterable[FolderChannelStains], layout: ChannelLayout | None
) -> FolderChannelStains | None:
    """The assignment of ``layout`` among ``assignments``, if one is recorded."""

    if layout is None:
        return None
    for assignment in assignments:
        if assignment.layout == layout:
            return assignment
    return None


def write_folder_channel_stains(
    run_folder: str | Path,
    stains: FolderChannelStains,
    *,
    declared: DeclaredMarkers | None = None,
) -> None:
    """Save one assignment per channel layout. In layouts, identify each layout by
    channel_convention and sorted channel_texts. Use channel text for
    channel_marker_ids, channels_not_measured and the optional cilium_model_channel
    so file order cannot change the assignment. Carry custom definitions in markers.

    Run-wide corrections override folder stains. Per-image decisions override both.
    Existing packages retain their saved stains. Clear an empty layout and remove the
    file when none remain.
    """

    already_carried = read_folder_channel_stains_marker_entries(run_folder)
    path = folder_channel_stains_path(run_folder)
    library = (local_declared_markers() if declared is None else declared).with_carried_entries(
        already_carried, scope=_source(path)
    )
    named_marker = stains.marker_ids.get(stains.cilium_model_channel or "")
    if named_marker is not None and not is_cilium_stain(named_marker, library.library):
        raise ValueError(
            f"channel {stains.cilium_model_channel!r} is named as the one the cilium model "
            f"reads but carries {named_marker!r}, which is not a cilium stain"
        )
    kept = [
        assignment
        for assignment in read_folder_channel_stains(run_folder)
        if assignment.layout != stains.layout
    ]
    if not stains.is_empty():
        kept.append(stains)
    if not kept:
        path.unlink(missing_ok=True)
        return
    kept.sort(key=lambda assignment: (assignment.layout.convention, assignment.layout.channel_texts))
    carried = library.entries_to_carry(
        marker_id for assignment in kept for marker_id in assignment.marker_ids.values()
    )
    payload: dict[str, Any] = {"layouts": [_entry(assignment) for assignment in kept]}
    if carried:
        payload[CARRIED_MARKERS_KEY] = carried_marker_entries_payload(carried)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, payload)


def _entry(stains: FolderChannelStains) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "channel_convention": stains.layout.convention,
        "channel_texts": list(stains.layout.channel_texts),
    }
    if stains.marker_ids:
        entry["channel_marker_ids"] = dict(stains.marker_ids)
    if stains.not_measured:
        entry["channels_not_measured"] = list(stains.not_measured)
    if stains.cilium_model_channel is not None:
        entry["cilium_model_channel"] = stains.cilium_model_channel
    return entry


def _from_entry(entry: object) -> FolderChannelStains:
    if not isinstance(entry, Mapping):
        raise TypeError("a channel layout entry is a mapping")
    convention = entry.get("channel_convention")
    texts = entry.get("channel_texts")
    if not isinstance(convention, str) or not isinstance(texts, list):
        raise TypeError("a channel layout entry names its convention and channel texts")
    markers = entry.get("channel_marker_ids") or {}
    not_measured = entry.get("channels_not_measured") or []
    if not isinstance(markers, Mapping) or not isinstance(not_measured, list):
        raise TypeError("channel markers are a mapping and channels not measured a list")
    named = entry.get("cilium_model_channel")
    if named is not None and not isinstance(named, str):
        raise TypeError("the channel the cilium model reads is named by its channel text")
    return FolderChannelStains(
        layout=ChannelLayout(convention=convention, channel_texts=tuple(str(t) for t in texts)),
        marker_ids={str(key): str(value) for key, value in markers.items()},
        not_measured=tuple(str(text) for text in not_measured),
        cilium_model_channel=named,
    )


__all__ = [
    "FOLDER_CHANNEL_STAINS_NAME",
    "FOLDER_CHANNEL_STAIN_SOURCE",
    "ChannelLayout",
    "FolderChannelStains",
    "channel_layout",
    "file_channel_text",
    "folder_channel_stains_for",
    "folder_channel_stains_from_positions",
    "folder_channel_stains_path",
    "folder_channel_stains_scope",
    "image_channel_texts",
    "read_folder_channel_stains",
    "read_folder_channel_stains_marker_entries",
    "write_folder_channel_stains",
]
