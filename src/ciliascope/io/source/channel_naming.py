"""Single-match sibling discovery from conventions declaring ``sibling_pattern``.

Exactly one convention must match a file stem: zero matches raise
:class:`NoMatchingConvention` (``LOADER_NOT_RECOGNIZED``), and two or more raise
``CONVENTION_PATTERN_AMBIGUOUS``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.source.channel_conventions import filename_stem, image_stem
from ciliascope.knowledge.registry import load_channel_conventions
from ciliascope.knowledge.types import ChannelConvention

_registered_convention_cache: tuple[ChannelConvention, ...] | None = None


class NoMatchingConvention(CiliaScopeError):
    """Raised when no registered convention's sibling pattern matches."""


def _invalidate_registry_cache() -> None:
    """Clear the cached sibling-discovery convention tuple."""
    global _registered_convention_cache
    _registered_convention_cache = None


def _registered_conventions() -> tuple[ChannelConvention, ...]:
    """Return conventions that can enumerate channel siblings."""
    global _registered_convention_cache
    if _registered_convention_cache is None:
        _registered_convention_cache = tuple(
            convention
            for convention in load_channel_conventions()
            if convention.sibling_pattern is not None
        )
    return _registered_convention_cache


def _sibling_regex(convention: ChannelConvention) -> re.Pattern[str]:
    if convention.sibling_pattern is None:
        raise ValueError(f"{convention.name!r} has no sibling_pattern")
    return re.compile(convention.sibling_pattern)


def _non_channel_matches(convention: ChannelConvention, stem: str) -> bool:
    return convention.matches_non_channel(stem)


def _channel_index_for(convention: ChannelConvention, stem: str) -> int | None:
    match = _sibling_regex(convention).search(image_stem(stem))
    if match is None:
        return None
    return int(match.group(1))


def _strip_sibling_suffix(convention: ChannelConvention, stem: str) -> str | None:
    stem = image_stem(stem)
    match = _sibling_regex(convention).search(stem)
    if match is None:
        return None
    return stem[: match.start()]


def _default_marker_for_index(
    convention: ChannelConvention,
    index: int,
) -> str | None:
    if convention.default_marker_by_index is None:
        return None
    return convention.default_marker_by_index.get(index)


def raise_convention_pattern_ambiguous(
    *,
    path: Path,
    candidates: Sequence[ChannelConvention],
) -> NoReturn:
    """Raise ``CiliaScopeError`` (``CONVENTION_PATTERN_AMBIGUOUS``) listing ``path`` and
    all matching ``candidates``.
    """
    names = ", ".join(c.name for c in candidates)
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS,
        message=(
            f"More than one channel-naming convention claims {path.name} "
            f"({names}); narrow the file-name pattern of one of them so "
            "that only one matches."
        ),
        context={"path": str(path), "candidates": [c.name for c in candidates]},
    )


def _resolve_convention_for(
    path: Path,
    *,
    registry: Sequence[ChannelConvention] | None = None,
) -> ChannelConvention:
    """Return the unique convention whose ``sibling_pattern`` matches ``path`` (ignoring
    ``.ome`` and non-channel siblings).

    Raises :class:`NoMatchingConvention` on zero matches and
    ``CONVENTION_PATTERN_AMBIGUOUS`` on multiple matches.
    """
    candidates = registry if registry is not None else _registered_conventions()
    stem = filename_stem(path.name)
    matches = [
        convention
        for convention in candidates
        if convention.sibling_pattern is not None
        and _sibling_regex(convention).search(stem) is not None
        and not _non_channel_matches(convention, stem)
    ]
    if len(matches) == 0:
        raise NoMatchingConvention(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=f"No channel-naming convention recognises {path.name}.",
            context={"path": str(path)},
        )
    if len(matches) > 1:
        raise_convention_pattern_ambiguous(path=path, candidates=matches)
    return matches[0]


def _resolve_siblings_under(
    convention: ChannelConvention,
    path: Path,
    stem_core: str,
) -> list[Path]:
    """Return sibling channel TIFFs whose stripped stem is ``stem_core``."""
    regex = _sibling_regex(convention)

    def _strip(stem: str) -> str | None:
        match = regex.search(stem)
        if match is None:
            return None
        return stem[: match.start()]

    return sorted(
        (
            p
            for p in path.parent.iterdir()
            if p.is_file()
            and p.suffix == path.suffix
            and _strip(filename_stem(p.name)) == stem_core
            and not _non_channel_matches(convention, filename_stem(p.name))
        ),
        key=lambda p: (
            int(m.group(1))
            if (m := regex.search(filename_stem(p.name))) is not None
            else -1
        ),
    )


def channel_filename_matches_registered_convention(
    stem: str,
    *,
    registry: Sequence[ChannelConvention] | None = None,
) -> bool:
    """Return whether ``stem`` (ignoring ``.ome``) matches any convention's
    ``sibling_pattern`` without matching its non-channel patterns.
    """
    stem = image_stem(stem)
    candidates = registry if registry is not None else _registered_conventions()
    for convention in candidates:
        if convention.sibling_pattern is None:
            continue
        if _sibling_regex(convention).search(stem) is None:
            continue
        if _non_channel_matches(convention, stem):
            continue
        return True
    return False
