"""Built-in filename-convention stain inference and per-run stain corrections.

Corrections map inferred stain ids to replacement stain ids across a run (keyed by
stain rather than channel index so missing channels stay aligned), marking corrected
channels ``user_confirmed`` and untouched channels ``inferred``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ciliascope.contracts.channels import SampleChannels
from ciliascope.io.source.channel_conventions import ChannelConvention, read_convention_stains
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibrary,
    is_measurement_marker,
)

StainCorrections = Mapping[str, str]
"""One run's corrections: each stain a file name reads, mapped to the stain kept for it."""


def names_a_stain(marker_id: str | None) -> bool:
    """Return whether ``marker_id`` is non-empty and not ``unknown-stain``."""

    return bool(marker_id) and marker_id != UNKNOWN_STAIN_MARKER_ID


def corrected_file_stains(
    read: Sequence[str | None], corrections: StainCorrections
) -> tuple[tuple[str | None, ...], tuple[str, ...]]:
    """Apply ``corrections`` (keyed by read stain) to ``read`` stains, returning
    ``(stains, sources)`` in channel order. Matched stains (including identity
    mappings) receive source ``"user_confirmed"``. All others keep their read value
    and source ``"inferred"``.
    """

    stains: list[str | None] = []
    sources: list[str] = []
    for marker_id in read:
        if marker_id is not None and names_a_stain(marker_id) and marker_id in corrections:
            stains.append(corrections[marker_id])
            sources.append("user_confirmed")
        else:
            stains.append(marker_id)
            sources.append("inferred")
    return tuple(stains), tuple(sources)


def stains_read_from_file_names(channels: SampleChannels | None) -> dict[int, str]:
    """Return ``{channel_index: marker_id}`` for channels in ``channels`` with source
    ``"inferred"`` and a real stain (empty if ``None``).
    """

    if channels is None:
        return {}
    return {
        assignment.index: assignment.marker_id
        for assignment in channels.assignments
        if assignment.marker_id_source == "inferred" and names_a_stain(assignment.marker_id)
    }


def file_name_stains(
    convention: ChannelConvention, channel_paths: Sequence[Path]
) -> dict[int, str]:
    """Return ``{channel_index: marker_id}`` read from ``channel_paths`` under a
    built-in ``convention`` via :func:`read_convention_stains`, or ``{}`` for
    non-built-in conventions.
    """

    if not convention.builtin:
        return {}
    read = read_convention_stains(convention, tuple(Path(path).name for path in channel_paths))
    return {
        index: marker_id
        for index, marker_id in enumerate(read)
        if marker_id is not None and names_a_stain(marker_id)
    }


def is_contested_inferred_stain(
    marker_id: str | None,
    marker_id_source: str | None,
    library: MarkerLibrary,
    *,
    read_by_file_name_convention: bool,
) -> bool:
    """Return whether an ``inferred`` measurement stain (centrosome/tubulin-network) was
    not read by a built-in filename convention and must be cleared for user naming.
    """

    return (
        not read_by_file_name_convention
        and marker_id_source == "inferred"
        and marker_id is not None
        and is_measurement_marker(marker_id, library)
    )


__all__ = [
    "StainCorrections",
    "corrected_file_stains",
    "file_name_stains",
    "is_contested_inferred_stain",
    "names_a_stain",
    "stains_read_from_file_names",
]
