"""Correcting, by channel, the stains a run's channel file names read.

A field of view delivered as one file per channel is read under a filename
convention, and a built-in convention reads each file's stain from its
channel number: Leica MICA's ``--C00`` DAPI, ``--C01`` ARL13B, ``--C02``
pericentrin. If an image has a channel file the layout has no stain rule
for, its positional measurement stains are left unnamed because the
channel order may differ. A correction can apply only to a stain still
read from the names. Where a lab's order differs, a folder run can be given
a correction for the whole run, as a map from each stain read to the stain kept
(:mod:`ciliascope.io.source.stain_corrections`).

:func:`named_channel_stain_corrections` builds that map from channel names
a person gives on the command line, ``C02`` is ``smo``: each named
channel's read stain is mapped to the stain named for it, once for every
folder of the run. A run handed the map plans every field whose file names
read that stain with the stain named, recorded as the person's
(``user_confirmed``). A channel left unnamed keeps the stain read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ciliascope.batch.field_plan import folder_tiffs, read_folder_layout, resolve_convention
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.source.channel_conventions import convention_label, read_convention_stains
from ciliascope.io.source.folder_survey import (
    OME_MULTICHANNELS,
    PACKED_CHANNELS,
    channel_name,
    channel_name_key,
)
from ciliascope.io.source.stain_corrections import names_a_stain
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID, MarkerLibrary


class ChannelStainNamingRefusal(CiliaScopeError):
    """Stains named by channel that cannot be used, refused before any folder is planned."""

    def __init__(self, message: str, **context: object) -> None:
        super().__init__(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT, message=message, context=context
        )


def _refusal(message: str, **context: object) -> ChannelStainNamingRefusal:
    return ChannelStainNamingRefusal(message, **context)


def known_marker_ids(library: MarkerLibrary) -> tuple[str, ...]:
    """The marker ids a channel's stain can be named as, sorted."""

    return tuple(
        sorted(
            entry.marker_id
            for entry in library
            if entry.bindable and entry.marker_id != UNKNOWN_STAIN_MARKER_ID
        )
    )


def _checked_names(
    named: Sequence[tuple[str, str]], library: MarkerLibrary
) -> dict[str, tuple[str, str]]:
    """The named stains by channel-name key, with the name as given; refused when unusable.

    Every stain must be a marker id of ``library`` that a channel can carry,
    and no channel may be named twice, under the same spelling of its name
    or another.
    """

    known = known_marker_ids(library)
    unknown = sorted({marker for _name, marker in named if marker not in known})
    if unknown:
        raise _refusal(
            f"{', '.join(repr(marker) for marker in unknown)} "
            f"{'is not a marker id' if len(unknown) == 1 else 'are not marker ids'} "
            f"of the marker library; the known marker ids are {', '.join(known)}",
            unknown_marker_ids=unknown,
            known_marker_ids=list(known),
        )
    by_key: dict[str, tuple[str, str]] = {}
    for name, marker in named:
        key = channel_name_key(name)
        if not key:
            raise _refusal(f"{name!r} names no channel", channel=name)
        if key in by_key:
            raise _refusal(
                f"channel {by_key[key][0]} is named twice ({by_key[key][0]} and {name})",
                channel=name,
            )
        by_key[key] = (name, marker)
    return by_key


def named_channel_stain_corrections(
    folders: Sequence[str | Path],
    named: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    convention_name: str | None = None,
    marker_library: MarkerLibrary | None = None,
) -> dict[str, str]:
    """Map stains read from built-in filename conventions to confirmed markers across
    the run. Reject ambiguous mappings, including a renamed stain shared with an
    unnamed channel. OME and packed planes are resolved separately.
    """

    pairs = tuple(named.items()) if isinstance(named, Mapping) else tuple(named)
    if not pairs:
        return {}
    library = marker_library if marker_library is not None else local_declared_markers().library
    by_key = _checked_names(pairs, library)

    given_convention = None
    if convention_name is not None and convention_name not in (
        OME_MULTICHANNELS.name,
        PACKED_CHANNELS.name,
    ):
        given_convention = resolve_convention(
            Path(folders[0]) if folders else Path(), (), convention_name=convention_name
        )
        convention_name = None

    channels_seen: dict[str, str] = {}
    read_by_key: dict[str, set[str]] = {}
    for folder in folders:
        folder_path = Path(folder)
        tiffs = folder_tiffs(folder_path) if folder_path.is_dir() else []
        if not tiffs:
            # The plan refuses a folder that is not there or holds no image.
            continue
        convention, survey = read_folder_layout(
            folder_path,
            tiffs,
            convention_name=convention_name,
            given_convention=given_convention,
        )
        if convention in (OME_MULTICHANNELS, PACKED_CHANNELS):
            continue
        read_in_folder: dict[str, set[str]] = {}
        for group in survey.fov_groups:
            read = read_convention_stains(convention, tuple(path.name for path in group.paths))
            for path, marker_id in zip(group.paths, read):
                name = channel_name(path, convention)
                if name is None:
                    continue
                key = channel_name_key(name)
                channels_seen.setdefault(key, name)
                stains = read_in_folder.setdefault(key, set())
                if marker_id is not None and names_a_stain(marker_id):
                    stains.add(marker_id)
        for key, (name, _marker) in by_key.items():
            if key not in read_in_folder:
                continue
            if not convention.builtin:
                raise _refusal(
                    f"the stains of the channel files in {folder_path} are the ones the "
                    f"convention {convention_label(convention)} [{convention.name}] gives "
                    f"them, which a person wrote; channel {name} is renamed by changing "
                    "that convention, not by naming its stain for a run",
                    folder=str(folder_path),
                    channel=name,
                )
            if not read_in_folder[key]:
                raise _refusal(
                    f"the file names of channel {name} in {folder_path} read no stain "
                    f"under {convention_label(convention)} [{convention.name}], so there "
                    "is no stain read to correct",
                    folder=str(folder_path),
                    channel=name,
                )
        for key, stains in read_in_folder.items():
            read_by_key.setdefault(key, set()).update(stains)

    missing = [name for key, (name, _marker) in by_key.items() if key not in read_by_key]
    if missing:
        carried = ", ".join(channels_seen[key] for key in sorted(channels_seen))
        raise _refusal(
            f"{'channel' if len(missing) == 1 else 'channels'} {', '.join(missing)} "
            f"{'is' if len(missing) == 1 else 'are'} not a channel of the channel files "
            "in these folders"
            + (f"; their channels are {carried}" if carried else
               "; none of them is delivered as one file per channel"),
            channels=missing,
            folder_channels=sorted(channels_seen.values()),
        )

    corrections: dict[str, str] = {}
    named_by: dict[str, str] = {}
    for key, (name, marker) in by_key.items():
        for read in sorted(read_by_key[key]):
            kept = corrections.get(read)
            if kept is not None and kept != marker:
                raise _refusal(
                    f"the file names of channels {named_by[read]} and {name} both read "
                    f"{read}, and they are named as different stains ({kept} and {marker})",
                    read_stain=read,
                )
            corrections[read] = marker
            named_by.setdefault(read, name)
    for key, stains in sorted(read_by_key.items()):
        if key in by_key:
            continue
        changed = sorted(read for read in stains if corrections.get(read, read) != read)
        if changed:
            read = changed[0]
            raise _refusal(
                f"the file names of channel {channels_seen[key]} read {read}, as do those "
                f"of channel {named_by[read]}, which is named {corrections[read]}; a stain "
                "named for one channel would change the other too, so name the stain of "
                f"channel {channels_seen[key]} as well (naming it {read} keeps it)",
                read_stain=read,
                channel=channels_seen[key],
            )
    return corrections


__all__ = [
    "ChannelStainNamingRefusal",
    "known_marker_ids",
    "named_channel_stain_corrections",
]
