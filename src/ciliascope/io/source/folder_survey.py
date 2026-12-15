"""Convention-aware FOV grouping for folders and trees of TIFFs.

Groups per-channel files by names alone (:func:`survey_folder`, :func:`survey_tree`),
or treats packed/OME-TIFFs as one field per file using lazy header classification
(:class:`TreeClassification`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads

from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    channel_rule_text,
    field_key,
    filename_stem,
    find_matching_rule,
)

_TIFF_SUFFIXES = (".tif", ".tiff")


@dataclass(frozen=True)
class FovGroup:
    """One field of view: ``prefix`` name and path-sorted channel ``paths``."""

    prefix: str
    paths: tuple[Path, ...]

    @property
    def channel_count(self) -> int:
        """The number of files in the field."""
        return len(self.paths)


@dataclass(frozen=True)
class FolderSurvey:
    """Grouped ``fov_groups`` (natural order per folder), ``unmatched`` files,
    ``convention``, root ``folder``, and ``opened_files`` flag.
    """

    folder: Path
    convention: ChannelConvention
    fov_groups: tuple[FovGroup, ...]
    unmatched: tuple[Path, ...]
    opened_files: bool = False

    @property
    def single_fov(self) -> bool:
        """Whether the survey holds at most one field."""
        return len(self.fov_groups) <= 1


@dataclass(frozen=True)
class TreeClassification:
    """Recorded TIFF tree walk with lazy, memoized per-file loader-id resolution so
    uniformity checks short-circuit at the first mismatch.
    """

    root: Path
    tiffs_by_folder: tuple[tuple[Path, tuple[Path, ...]], ...]
    _channel_conventions: tuple[ChannelConvention, ...] | None = field(
        repr=False
    )
    _loader_ids: dict[Path, str | None] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def tiffs(self) -> tuple[Path, ...]:
        """Every TIFF of the tree, folder by folder."""
        return tuple(
            tiff
            for _folder, folder_tiffs in self.tiffs_by_folder
            for tiff in folder_tiffs
        )

    def uniformly(self, loader_id: str) -> bool:
        """Whether the tree has TIFFs and every one resolves to ``loader_id``."""
        tiffs = self.tiffs
        if not tiffs:
            return False
        for tiff in tiffs:
            if self._loader_id_for(tiff) != loader_id:
                return False
        return True

    def folder_uniformly(
        self, folder_tiffs: tuple[Path, ...], loader_id: str
    ) -> bool:
        """Whether ``folder_tiffs`` is non-empty and every one resolves to ``loader_id``."""
        if not folder_tiffs:
            return False
        for tiff in folder_tiffs:
            if self._loader_id_for(tiff) != loader_id:
                return False
        return True

    def _loader_id_for(self, path: Path) -> str | None:
        path = Path(path)
        if path not in self._loader_ids:
            self._loader_ids[path] = _resolve_loader_id(
                path, channel_conventions=self._channel_conventions
            )
        return self._loader_ids[path]


# A folder whose channels are packed inside each file has no per-file channel
# convention: the channels are the colour/sample planes of one array, not
# separate sibling files. This sentinel convention records that, carrying no
# rules and no FOV separator so it never groups files as channels.
PACKED_CHANNELS = ChannelConvention(
    name="packed_channels",
    display_name="Channels packed within each file",
    builtin=True,
    fov_separator=None,
    rules=(),
)

# OME-TIFFs also keep all channels inside one physical file, but unlike a
# rendered RGB overlay they are raw acquisitions with explicit axis metadata.
# Keeping a distinct sentinel prevents the folder runner from stamping raw OME
# data as overlay-derived or asking for a channel choice that OME already names.
OME_MULTICHANNELS = ChannelConvention(
    name="ome_multichannel",
    display_name="OME-TIFF fields",
    builtin=True,
    fov_separator=None,
    rules=(),
)

def _natural_sort_key(text: str):
    """Sort key that treats embedded digit runs as integers."""
    parts = re.split(r"(\d+)", text)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _non_channel_matches(convention: ChannelConvention, stem: str) -> bool:
    return convention.matches_non_channel(stem)


def _matches_channel_part(
    convention: ChannelConvention,
    *,
    stem: str,
    channel_part: str,
) -> bool:
    if _non_channel_matches(convention, stem):
        return False
    if convention.sibling_pattern is not None:
        return re.search(convention.sibling_pattern, channel_part) is not None
    return find_matching_rule(channel_part, convention) is not None


def _separator_parts(
    stem: str, convention: ChannelConvention
) -> tuple[str, str] | None:
    """Split ``stem`` at the last ``fov_separator`` into ``(fov_prefix, channel_part)``
    when the channel part matches ``convention``, else ``None``.
    """
    separator = convention.fov_separator
    if separator is None:
        return None
    sep_index = stem.rfind(separator)
    if sep_index < 0:
        return None
    fov_prefix = stem[:sep_index]
    channel_part = stem[sep_index:]
    if not _matches_channel_part(convention, stem=stem, channel_part=channel_part):
        return None
    return fov_prefix, channel_part


def channel_text(path: Path, convention: ChannelConvention) -> str | None:
    """Return the channel-identifying text of ``path`` under ``convention`` (from the
    last ``fov_separator`` on, or the matched rule span), or ``None``.
    """
    stem = filename_stem(Path(path).name)
    if convention.fov_separator is not None:
        parts = _separator_parts(stem, convention)
        return None if parts is None else parts[1]
    return channel_rule_text(stem, convention)


def channel_name(path: Path, convention: ChannelConvention) -> str | None:
    """Return :func:`channel_text` stripped of leading punctuation (e.g. ``C03`` from
    ``--C03``), or ``None``.
    """

    text = channel_text(path, convention)
    if text is None:
        return None
    name = _strip_leading_punctuation(text)
    return name or None


def channel_name_key(name: str) -> str:
    """Normalize a channel name by stripping whitespace/leading punctuation and
    case-folding (e.g. ``--C02`` -> ``c02``).
    """

    return _strip_leading_punctuation(name.strip()).casefold()


def _strip_leading_punctuation(text: str) -> str:
    index = 0
    while index < len(text) and not text[index].isalnum():
        index += 1
    return text[index:]


def survey_folder(
    tiffs: list[Path],
    convention: ChannelConvention,
) -> FolderSurvey:
    """Group one folder's ``tiffs`` into :class:`FovGroup`s (natural prefix order,
    path-sorted files) and ``unmatched`` under ``convention``.

    Splits stems (ignoring ``.ome``) at the last ``fov_separator`` when defined,
    otherwise groups by :func:`field_key` after cutting out the matched channel text.
    """
    separator = convention.fov_separator

    if separator is None:
        return _survey_by_channel_text(tiffs, convention)

    groups: dict[str, list[Path]] = {}
    unmatched: list[Path] = []

    for path in tiffs:
        parts = _separator_parts(filename_stem(path.name), convention)
        if parts is None:
            unmatched.append(path)
            continue
        fov_prefix, _channel_part = parts
        groups.setdefault(fov_prefix, []).append(path)

    sorted_prefixes = sorted(groups.keys(), key=_natural_sort_key)
    fov_groups = tuple(
        FovGroup(prefix=prefix, paths=tuple(sorted(groups[prefix])))
        for prefix in sorted_prefixes
    )

    return FolderSurvey(
        folder=tiffs[0].parent if tiffs else Path(),
        convention=convention,
        fov_groups=fov_groups,
        unmatched=tuple(unmatched),
    )


def _survey_by_channel_text(
    tiffs: list[Path], convention: ChannelConvention
) -> FolderSurvey:
    groups: dict[str, list[Path]] = {}
    unmatched: list[Path] = []
    for path in tiffs:
        key = field_key(filename_stem(path.name), convention)
        if key is None:
            unmatched.append(path)
            continue
        groups.setdefault(key[0], []).append(path)
    return FolderSurvey(
        folder=tiffs[0].parent if tiffs else Path(),
        convention=convention,
        fov_groups=tuple(
            FovGroup(prefix=prefix, paths=tuple(sorted(groups[prefix])))
            for prefix in sorted(groups, key=_natural_sort_key)
        ),
        unmatched=tuple(unmatched),
    )


def _survey_one_file_per_field(
    tiffs: list[Path], convention: ChannelConvention
) -> FolderSurvey:
    """Wrap each sorted TIFF in ``tiffs`` as its own single-path :class:`FovGroup` under
    ``convention``.
    """
    ordered = sorted(tiffs)
    fov_groups = tuple(FovGroup(prefix=p.stem, paths=(p,)) for p in ordered)
    return FolderSurvey(
        folder=ordered[0].parent if ordered else Path(),
        convention=convention,
        fov_groups=fov_groups,
        unmatched=(),
    )


def survey_packed_folder(tiffs: list[Path]) -> FolderSurvey:
    """Survey a folder of plain TIFFs whose channels are packed per file."""

    return _survey_one_file_per_field(tiffs, PACKED_CHANNELS)


def survey_ome_folder(tiffs: list[Path]) -> FolderSurvey:
    """Survey a folder of OME-TIFF fields, one complete field per file."""

    return _survey_one_file_per_field(tiffs, OME_MULTICHANNELS)


def folder_tiffs(folder: Path) -> list[Path]:
    """The TIFF files sitting directly in ``folder``, path-sorted."""

    return sorted(
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower() in _TIFF_SUFFIXES and p.is_file()
    )


def discover_tiff_folders(root: Path) -> tuple[Path, ...]:
    """Walk ``root`` depth-first (sorted subdirectories) and return every folder
    directly containing at least one ``.tif``/``.tiff`` file.
    """

    root = Path(root)
    folders: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if any(name.lower().endswith(_TIFF_SUFFIXES) for name in filenames):
            folders.append(Path(dirpath))
    return tuple(folders)


def files_uniformly_resolve_to(
    tiffs: Sequence[Path],
    loader_id: str,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
    memo: dict[Path, str | None] | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> bool:
    """Return whether ``tiffs`` is non-empty and every file resolves to ``loader_id``,
    short-circuiting at the first mismatch and updating ``memo`` in place.
    """

    if not tiffs:
        return False
    resolved = memo if memo is not None else {}
    for candidate in tiffs:
        path = Path(candidate)
        if path not in resolved:
            resolved[path] = _resolve_loader_id(
                path, channel_conventions=channel_conventions, file_reads=file_reads
            )
        if resolved[path] != loader_id:
            return False
    return True


def _resolve_loader_id(
    path: Path,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None,
    file_reads: PixelSizeFileReads | None = None,
) -> str | None:
    """Resolve one TIFF while memoizing its header facts within the lookup."""

    from ciliascope.io.source.loaders import find_loader_for, read_tiff_header_facts

    facts_read = False
    header_facts = None

    def header_facts_for():
        nonlocal facts_read, header_facts
        if not facts_read:
            header_facts = read_tiff_header_facts(path, file_reads=file_reads)
            facts_read = True
        return header_facts

    loader = find_loader_for(
        (path,),
        channel_conventions=channel_conventions,
        header_facts_for=header_facts_for,
    )
    return loader.loader_id if loader is not None else None


def classify_tree(
    root: Path,
    *,
    channel_conventions: tuple[ChannelConvention, ...] | None = None,
) -> TreeClassification:
    """Record every TIFF in a tree for lazy loader resolution."""

    root = Path(root)
    tiffs_by_folder: list[tuple[Path, tuple[Path, ...]]] = []
    for folder in discover_tiff_folders(root):
        tiffs = tuple(folder_tiffs(folder))
        tiffs_by_folder.append((folder, tiffs))
    return TreeClassification(
        root=root,
        tiffs_by_folder=tuple(tiffs_by_folder),
        _channel_conventions=channel_conventions,
    )


def survey_tree(root: Path, convention: ChannelConvention) -> FolderSurvey:
    """Survey all TIFF folders under ``root`` with ``convention`` and concatenate their
    FOV groups in :func:`discover_tiff_folders` order.

    Folders yielding zero FOV groups are skipped completely (their files are not
    added to ``unmatched``).
    """

    root = Path(root)
    groups: list[FovGroup] = []
    unmatched: list[Path] = []
    for folder in discover_tiff_folders(root):
        sub = survey_folder(folder_tiffs(folder), convention)
        if not sub.fov_groups:
            continue
        groups.extend(sub.fov_groups)
        unmatched.extend(sub.unmatched)
    return FolderSurvey(
        folder=root,
        convention=convention,
        fov_groups=tuple(groups),
        unmatched=tuple(unmatched),
    )


def survey_packed_tree_from(classification: TreeClassification) -> FolderSurvey:
    """Build a :data:`PACKED_CHANNELS` survey from ``classification``, including only
    folders whose every TIFF resolves to ``PackedChannelTiffLoader``.
    """

    from ciliascope.io.source.loaders import PackedChannelTiffLoader

    groups: list[FovGroup] = []
    for _folder, tiffs in classification.tiffs_by_folder:
        if not classification.folder_uniformly(
            tiffs, PackedChannelTiffLoader.loader_id
        ):
            continue
        groups.extend(survey_packed_folder(list(tiffs)).fov_groups)
    return FolderSurvey(
        folder=classification.root,
        convention=PACKED_CHANNELS,
        fov_groups=tuple(groups),
        unmatched=(),
    )


def survey_ome_tree_from(classification: TreeClassification) -> FolderSurvey:
    """Build an :data:`OME_MULTICHANNELS` survey from ``classification``, including only
    folders whose every TIFF resolves to ``GenericOmeTiffLoader``.
    """

    from ciliascope.io.source.loaders import GenericOmeTiffLoader

    groups: list[FovGroup] = []
    for _folder, tiffs in classification.tiffs_by_folder:
        if not classification.folder_uniformly(
            tiffs, GenericOmeTiffLoader.loader_id
        ):
            continue
        groups.extend(survey_ome_folder(list(tiffs)).fov_groups)
    return FolderSurvey(
        folder=classification.root,
        convention=OME_MULTICHANNELS,
        fov_groups=tuple(groups),
        unmatched=(),
    )


def field_source_folder(group: FovGroup) -> Path:
    """The folder a field's channel TIFFs live in."""

    return group.paths[0].parent


def grouping_level_names(root: Path, survey: FolderSurvey) -> tuple[tuple[str, ...], ...]:
    """Return sorted distinct folder names per nesting depth (level 0 = outermost under
    ``root``) across all fields in ``survey``, ignoring fields outside ``root``.
    """

    root = Path(root)
    per_level: list[set[str]] = []
    for group in survey.fov_groups:
        levels = _field_levels(root, field_source_folder(group))
        for depth, name in enumerate(levels):
            while len(per_level) <= depth:
                per_level.append(set())
            per_level[depth].add(name)
    return tuple(tuple(sorted(names)) for names in per_level)


def group_tag_for_field(root: Path, group: FovGroup, level: int) -> str | None:
    """Return the folder name at ``level`` (0 = outermost under ``root``) for ``group``,
    or ``None`` if out of range or outside ``root``.
    """

    levels = _field_levels(Path(root), field_source_folder(group))
    if level < 0 or level >= len(levels):
        return None
    return levels[level]


def _field_levels(root: Path, field_folder: Path) -> tuple[str, ...]:
    """Return relative path parts from ``root`` to ``field_folder``, or ``()`` if equal
    to or outside ``root``.
    """

    try:
        relative = field_folder.relative_to(root)
    except ValueError:
        return ()
    if str(relative) == ".":
        return ()
    return relative.parts
