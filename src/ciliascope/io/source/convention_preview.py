"""Filename-only channel-part guessing and convention preview before folder loading."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    build_marker_names_convention,
    filename_stem,
    find_matching_rule,
    read_convention_stains,
    rule_text,
)
from ciliascope.io.source.folder_survey import _natural_sort_key, survey_folder
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.knowledge.types import ChannelRule

_PART_SPLIT = re.compile(r"[-_. ]+")

# A channel position holds at least two values (one value says nothing about
# which file is which channel) and at most eight: no widefield or confocal
# export in the recorded vendor schemes carries more channels per image.
_MIN_CHANNELS = 2
_MAX_CHANNELS = 8
_MIN_SCORE = 0.5


def guess_channel_parts(
    stems: Sequence[str], *, library: MarkerLibrary | None = None
) -> tuple[str, ...]:
    """Infer channel names from positions with 2–8 values in filenames of the most
    common part count. Require at least half the field groups to be complete. Break
    ties by known marker, then rightmost position.
    """
    split = [tuple(_PART_SPLIT.split(stem)) for stem in stems]
    split = [parts for parts in split if parts]
    if not split:
        return ()
    count = Counter(len(parts) for parts in split).most_common(1)[0][0]
    if count < 2:
        return ()
    rows = [parts for parts in split if len(parts) == count]
    if library is None:
        library = local_declared_markers().library

    best: tuple[float, bool, int] | None = None
    best_values: tuple[str, ...] = ()
    for position in range(count):
        values = {parts[position] for parts in rows}
        if not _MIN_CHANNELS <= len(values) <= _MAX_CHANNELS:
            continue
        groups = Counter(parts[:position] + parts[position + 1 :] for parts in rows)
        score = sum(1 for size in groups.values() if size == len(values)) / len(groups)
        if score < _MIN_SCORE:
            continue
        names_marker = any(
            suggest_marker_for_part(value, library=library) is not None
            for value in values
        )
        rank = (score, names_marker, position)
        if best is None or rank > best:
            best = rank
            best_values = tuple(sorted(values, key=_natural_sort_key))
    return best_values


def suggest_marker_for_part(
    part: str, *, library: MarkerLibrary | None = None
) -> str | None:
    """Return the marker id matching ``part`` exactly (case-insensitive, stripped)
    against ``build_marker_names_convention``, or ``None``.
    """
    wanted = part.strip().casefold()
    if not wanted:
        return None
    for rule in build_marker_names_convention(library).rules:
        if rule.pattern.strip().casefold() == wanted:
            return rule.marker_id
    return None


@dataclass(frozen=True)
class PreviewImage:
    """One previewed image: ``name``, ``files`` with stains (keeping duplicates),
    ``missing_markers``, ``repeated_markers``, and ``open_files`` per open rule.
    """

    name: str
    files: tuple[tuple[str, str | None], ...]
    missing_markers: tuple[str, ...]
    repeated_markers: tuple[str, ...]
    open_files: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def missing_open_channels(self) -> tuple[str, ...]:
        return tuple(text for text, names in self.open_files if not names)

    @property
    def repeated_open_channels(self) -> tuple[str, ...]:
        return tuple(text for text, names in self.open_files if len(names) > 1)

    @property
    def complete(self) -> bool:
        """Every stain and every open channel once, and no file left unread."""
        in_open = {name for _text, names in self.open_files for name in names}
        return (
            not self.missing_markers
            and not self.repeated_markers
            and not self.missing_open_channels
            and not self.repeated_open_channels
            and all(
                marker is not None or name in in_open for name, marker in self.files
            )
        )


@dataclass(frozen=True)
class ConventionPreview:
    """Preview of a convention over filenames: ``expected_markers``, ``images``,
    ``unmatched``, ``ignored`` non-channel siblings, and ``open_rules``.
    """

    expected_markers: tuple[str, ...]
    images: tuple[PreviewImage, ...]
    unmatched: tuple[str, ...]
    ignored: tuple[str, ...]
    open_rules: tuple[ChannelRule, ...] = ()

    @property
    def open_channels(self) -> tuple[str, ...]:
        return tuple(rule_text(rule) for rule in self.open_rules)

    @property
    def complete_images(self) -> int:
        return sum(1 for image in self.images if image.complete)

    @property
    def classifies_folder(self) -> bool:
        """Whether at least one image carries every channel once."""
        return self.complete_images > 0


def preview_convention(
    filenames: Sequence[str], convention: ChannelConvention
) -> ConventionPreview:
    """Preview how ``convention`` groups ``filenames`` using :func:`survey_folder`,
    reporting missing/repeated markers, open-channel files, unmatched, and ignored
    files.
    """
    expected = tuple(
        dict.fromkeys(rule.marker_id for rule in convention.rules if rule.names_stain)
    )
    open_rules = tuple(
        dict.fromkeys(rule for rule in convention.rules if not rule.names_stain)
    )
    survey = survey_folder([Path(name) for name in filenames], convention)

    images: list[PreviewImage] = []
    for group in survey.fov_groups:
        rules = [
            (path.name, _rule_for(filename_stem(path.name), convention))
            for path in group.paths
        ]
        names = tuple(path.name for path in group.paths)
        markers = read_convention_stains(
            convention, names, allow_duplicate_stains=True,
        )
        files = tuple(zip(names, markers, strict=True))
        present = Counter(marker for _name, marker in files if marker is not None)
        open_files = tuple(
            (
                rule_text(open_rule),
                tuple(name for name, rule in rules if rule == open_rule),
            )
            for open_rule in open_rules
        )
        images.append(
            PreviewImage(
                name=group.prefix,
                files=files,
                missing_markers=tuple(m for m in expected if m not in present),
                repeated_markers=tuple(m for m in expected if present[m] > 1),
                open_files=open_files,
            )
        )

    unmatched: list[str] = []
    ignored: list[str] = []
    for path in survey.unmatched:
        stem = filename_stem(path.name)
        (ignored if convention.matches_non_channel(stem) else unmatched).append(
            path.name
        )
    return ConventionPreview(
        expected_markers=expected,
        images=tuple(images),
        unmatched=tuple(unmatched),
        ignored=tuple(ignored),
        open_rules=open_rules,
    )


def _rule_for(stem: str, convention: ChannelConvention) -> ChannelRule | None:
    if convention.fov_separator is not None:
        separator_at = stem.rfind(convention.fov_separator)
        stem = stem[separator_at:] if separator_at >= 0 else stem
    return find_matching_rule(stem, convention)
