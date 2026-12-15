"""Filename-only channel convention detection across a folder of TIFFs. Evaluates
conventions per field via :func:`read_folder_conventions` without opening files. A
unique whole reading selects the folder's convention.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    filename_stem,
    find_matching_rule,
    match_convention,
    read_convention_stains,
)
from ciliascope.io.source.folder_survey import (
    FolderSurvey,
    discover_tiff_folders,
    folder_tiffs,
    survey_folder,
    survey_tree,
)


@dataclass(frozen=True)
class ConventionReading:
    """One convention's per-field grouping of a folder: ``fields`` (channel paths and
    stains), ``left_out`` channel files, and ``repeated`` duplicate-marker files.
    """

    convention: ChannelConvention
    fields: tuple[tuple[tuple[Path, str | None], ...], ...]
    left_out: tuple[Path, ...]
    repeated: tuple[Path, ...] = ()

    @property
    def unnamed(self) -> tuple[Path, ...]:
        """Channel files of a field with no stain read."""
        return tuple(
            path
            for field in self.fields
            for path, marker in field
            if marker is None and path not in self.repeated
        )

    @property
    def files_read(self) -> int:
        """Files placed in a field with a marker of their own."""
        return sum(
            1 for field in self.fields for _path, marker in field if marker is not None
        )

    @property
    def whole(self) -> bool:
        """Whether the reading leaves out no file and repeats no marker in a field."""
        return bool(self.fields) and not self.left_out and not self.repeated

    @property
    def channel_counts(self) -> tuple[int, ...]:
        """The number of channel files in each field, in field order."""
        return tuple(len(field) for field in self.fields)

    def _assignment(self) -> frozenset[frozenset[tuple[Path, str | None]]]:
        return frozenset(frozenset(field) for field in self.fields)


@dataclass(frozen=True)
class FolderConventionReadings:
    """Deduplicated ``whole`` (convention order) and ``partial`` (best-first) convention
    readings for a folder.

    Deduplication runs on rule-level assignments before built-in measurement-stain
    omissions, so distinct layouts may still expose identical final stains.
    """

    whole: tuple[ConventionReading, ...]
    partial: tuple[ConventionReading, ...]

    @property
    def recognised(self) -> ConventionReading | None:
        """The folder's reading when exactly one is whole, else ``None``."""
        return self.whole[0] if len(self.whole) == 1 else None

    @property
    def candidates(self) -> tuple[ConventionReading, ...]:
        """Whole readings first, then partial ones, as a choice is offered."""
        return (*self.whole, *self.partial)


def read_folder_conventions(
    tiffs: Sequence[Path],
    conventions: Sequence[ChannelConvention],
) -> FolderConventionReadings:
    """Group files per folder. A complete reading places every eligible file without
    repeating a marker in a field. Prefer user then vendor conventions for equivalent
    assignments. Rank partial matches by most files read, then most named channels
    per field on average, then input order.
    """

    by_folder = _by_folder(tiffs)

    surveyed: list[tuple[ChannelConvention, tuple, set[Path], set[Path]]] = []
    for convention in conventions:
        fields: list[tuple[tuple[Path, str | None], ...]] = []
        unread_channels: set[Path] = set()
        grouped_folders: set[Path] = set()
        for folder, paths in by_folder.items():
            survey = survey_folder(sorted(paths), convention)
            if survey.fov_groups:
                grouped_folders.add(folder)
            for group in survey.fov_groups:
                markers = match_convention(
                    convention, tuple(path.name for path in group.paths)
                )
                fields.append(tuple(zip(group.paths, markers)))
            if convention.sibling_pattern is None:
                names = [group.prefix for group in survey.fov_groups if group.prefix]
                unread_channels.update(
                    path
                    for path in survey.unmatched
                    if _extends_a_field_name(filename_stem(path.name), names)
                )
        if any(marker is not None for field in fields for _path, marker in field):
            surveyed.append((convention, tuple(fields), unread_channels, grouped_folders))

    placed_by_any = {
        path
        for _convention, fields, _unread, _grouped in surveyed
        for field in fields
        for path, _marker in field
    }

    readings: list[ConventionReading] = []
    for convention, fields, unread_channels, grouped_folders in surveyed:
        placed = {path for field in fields for path, _marker in field}
        left_out = {
            path
            for path in (placed_by_any - placed) | unread_channels
            if _could_be_its_channel(convention, path, grouped_folders)
        }
        readings.append(
            ConventionReading(
                convention=convention,
                fields=fields,
                left_out=tuple(sorted(left_out)),
                repeated=tuple(
                    path
                    for field in fields
                    for path, marker in field
                    if marker is None
                    and _repeats_a_stain(filename_stem(path.name), convention)
                ),
            )
        )

    order = {id(reading): index for index, reading in enumerate(readings)}

    def _preference(reading: ConventionReading) -> tuple[bool, bool, int]:
        return (
            reading.convention.builtin,
            reading.convention.vendor is None,
            order[id(reading)],
        )

    def _distinct(group: list[ConventionReading]) -> list[ConventionReading]:
        kept: dict[frozenset, ConventionReading] = {}
        for reading in sorted(group, key=_preference):
            kept.setdefault(reading._assignment(), reading)
        return list(kept.values())

    whole = sorted(
        _distinct([reading for reading in readings if reading.whole]),
        key=lambda reading: order[id(reading)],
    )
    partial = sorted(
        _distinct([reading for reading in readings if not reading.whole]),
        key=lambda reading: (
            -reading.files_read,
            -(reading.files_read / max(len(reading.fields), 1)),
            order[id(reading)],
        ),
    )
    # Decide which layout fits from the stains its rules name, then omit
    # positional measurement stains for images with a channel file the
    # built-in layout has no stain rule for.
    def _with_read_stains(reading: ConventionReading) -> ConventionReading:
        fields = []
        for field in reading.fields:
            paths = tuple(path for path, _marker in field)
            markers = read_convention_stains(
                reading.convention, tuple(path.name for path in paths)
            )
            fields.append(tuple(zip(paths, markers, strict=True)))
        return replace(reading, fields=tuple(fields))

    return FolderConventionReadings(
        whole=tuple(_with_read_stains(reading) for reading in whole),
        partial=tuple(_with_read_stains(reading) for reading in partial),
    )


def groups_any_image(
    tiffs: Sequence[Path], convention: ChannelConvention
) -> bool:
    """Return whether ``convention`` forms at least one FOV group in any folder of
    ``tiffs``.
    """

    return any(
        survey_folder(sorted(paths), convention).fov_groups
        for paths in _by_folder(tiffs).values()
    )


def survey_tree_under_pick(
    root: Path,
    picked: ChannelConvention,
    conventions: Sequence[ChannelConvention],
) -> FolderSurvey:
    """Survey ``root`` under ``picked`` and append to ``unmatched`` any files from
    skipped folders that another convention in ``conventions`` groups into images.
    """

    root = Path(root)
    survey = survey_tree(root, picked)
    read_folders = {group.paths[0].parent for group in survey.fov_groups}
    passed_over: list[Path] = []
    for folder in discover_tiff_folders(root):
        if folder in read_folders:
            continue
        tiffs = folder_tiffs(folder)
        passed_over.extend(
            sorted(
                {
                    path
                    for convention in conventions
                    if convention.name != picked.name
                    for group in survey_folder(tiffs, convention).fov_groups
                    for path in group.paths
                }
            )
        )
    if not passed_over:
        return survey
    return replace(survey, unmatched=(*survey.unmatched, *passed_over))


def survey_tree_under_convention_in_force(
    root: Path,
    picked: ChannelConvention,
    conventions: Sequence[ChannelConvention],
) -> FolderSurvey:
    """Survey ``root`` under ``picked`` if it groups any image, else fall back to the
    unique whole reading in ``conventions`` (or return the empty ``picked`` survey).
    """

    root = Path(root)
    survey = survey_tree_under_pick(root, picked, conventions)
    if survey.fov_groups:
        return survey
    tiffs = [
        tiff for folder in discover_tiff_folders(root) for tiff in folder_tiffs(folder)
    ]
    recognised = read_folder_conventions(tiffs, conventions).recognised
    if recognised is None:
        return survey
    return survey_tree(root, recognised.convention)


def _could_be_its_channel(
    convention: ChannelConvention, path: Path, grouped_folders: set[Path]
) -> bool:
    """Return whether an unplaced ``path`` counts as missed by ``convention`` (false for
    non-channel siblings, and for files lacking ``sibling_pattern`` in
    already-grouped folders).
    """

    stem = filename_stem(path.name)
    if convention.matches_non_channel(stem):
        return False
    if convention.sibling_pattern is None or path.parent not in grouped_folders:
        return True
    return re.search(convention.sibling_pattern, stem) is not None


def _by_folder(tiffs: Sequence[Path]) -> dict[Path, list[Path]]:
    """``tiffs`` by the folder holding each, in the order given."""

    by_folder: dict[Path, list[Path]] = {}
    for path in tiffs:
        path = Path(path)
        by_folder.setdefault(path.parent, []).append(path)
    return by_folder


def _repeats_a_stain(stem: str, convention: ChannelConvention) -> bool:
    """Return whether ``stem`` matches a stain-naming rule (indicating an unmapped file
    lost its marker to a duplicate rather than having an open rule).
    """

    rule = find_matching_rule(stem, convention)
    return rule is not None and rule.names_stain


_NAME_SEPARATORS = "-_. "


def _extends_a_field_name(stem: str, field_names: Sequence[str]) -> bool:
    """Whether ``stem`` is one of ``field_names`` followed by a separator and more."""
    return any(
        len(stem) > len(name) + 1
        and stem.startswith(name)
        and stem[len(name)] in _NAME_SEPARATORS
        for name in field_names
    )
