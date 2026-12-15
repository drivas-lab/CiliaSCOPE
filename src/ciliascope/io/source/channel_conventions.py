"""Channel naming conventions mapping filenames to FOV keys and biological markers.

Loads built-in YAML conventions from ``ciliascope.knowledge``, builds the dynamic
``marker_names`` convention, and resolves per-file stains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ciliascope.knowledge.registry import load_channel_conventions
from ciliascope.knowledge.types import ChannelConvention, ChannelRule
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import (
    MarkerLibrary,
    bundled_marker_library,
    is_measurement_marker,
)


MARKER_NAMES_CONVENTION_NAME = "marker_names"
MARKER_NAMES_CONVENTION_DISPLAY = "Fluorescence marker names"
# The name of the one-off convention a person builds by assigning each file
# of one image to a marker by hand. It is never saved as a convention; a run
# planned under it records its rules (see the run record's
# ``channel_convention_definition``).
MANUAL_ASSIGNMENT_CONVENTION_NAME = "_manual_assignment"


def _builtin_by_name(name: str) -> ChannelConvention:
    for convention in load_channel_conventions(user_dir=None, lab_dir=None):
        if convention.name == name:
            return convention
    raise RuntimeError(f"missing built-in channel convention {name!r}")


LEICA_CONVENTION = _builtin_by_name("leica_mica_double_dash")
KEYENCE_BZX_CILIA_ANNOTATION_CONVENTION = _builtin_by_name(
    "keyence_bzx_cilia_annotation_ch_one_based"
)
GENERIC_CNN_CONVENTION = _builtin_by_name("generic_numeric")


def convention_label(convention: ChannelConvention) -> str:
    """Return the human label for a channel convention."""
    return (convention.display_name or convention.name).strip()


def convention_marker_source(convention: ChannelConvention) -> str:
    """Return ``"inferred"`` for built-in conventions and ``"user_confirmed"`` for
    user-written ones.
    """
    return "inferred" if convention.builtin else "user_confirmed"


def convention_identity_key(value: str) -> str:
    """Return the collision key for convention names and display labels."""
    return " ".join(value.split()).casefold()


def build_marker_names_convention(
    library: MarkerLibrary | None = None,
) -> ChannelConvention:
    """Build the dynamic built-in ``marker_names`` convention from ``library`` (or local
    declared markers).

    Creates one deduplicated case-insensitive substring rule per display name and
    alias of each bindable marker (excluding ``unknown-stain``), with no field
    separator or sibling pattern.
    """

    if library is None:
        library = local_declared_markers().library
    rules: list[ChannelRule] = []
    seen: set[tuple[str, str]] = set()
    for entry in library:
        if not entry.bindable:
            continue
        marker_id = entry.marker_id
        candidates: list[str] = []
        display = entry.display_name.strip()
        if display:
            candidates.append(display)
        candidates.extend(entry.aliases)
        for pattern in candidates:
            pattern = pattern.strip()
            if not pattern:
                continue
            key = (marker_id, pattern.lower())
            if key in seen:
                continue
            seen.add(key)
            rules.append(ChannelRule(marker_id=marker_id, pattern=pattern))
    return ChannelConvention(
        name=MARKER_NAMES_CONVENTION_NAME,
        display_name=MARKER_NAMES_CONVENTION_DISPLAY,
        builtin=True,
        vendor=None,
        fov_separator=None,
        sibling_pattern=None,
        rules=tuple(rules),
    )


def builtin_conventions() -> tuple[ChannelConvention, ...]:
    """Return active built-in and overlay channel conventions."""
    return load_channel_conventions() + (build_marker_names_convention(),)


def packaged_builtin_conventions() -> tuple[ChannelConvention, ...]:
    """Return the packaged built-in channel conventions without overlays."""
    return load_channel_conventions(user_dir=None, lab_dir=None) + (
        build_marker_names_convention(bundled_marker_library()),
    )


# A name part is the text between separators in a file name: in
# ``ctrl_Pos001_dapi`` the parts are ``ctrl``, ``Pos001`` and ``dapi``. A rule
# typed as plain text matches only a whole part, so ``c1`` finds ``img_c1``
# but not ``img_c10``, and the text of a channel is never found inside the
# name of a position or a condition.
_PART_SEPARATORS = "-_. "
_WHOLE_PART_PREFIX = r"(?<![^\-_. ])"
_WHOLE_PART_SUFFIX = r"(?![^\-_. ])"


# An OME-TIFF name carries ``.ome`` before its extension, so the stem of
# ``Image001_ch00.ome.tif`` is ``Image001_ch00.ome``. The marker says how the
# file is written, not which image or channel it holds; it is set aside
# before any rule reads the name, so a per-channel OME export is read like
# the plain TIFFs of the same instrument.
_OME_MARKER = ".ome"


def image_stem(stem: str) -> str:
    """``stem`` without the ``.ome`` marker an OME-TIFF file name carries."""
    if stem.lower().endswith(_OME_MARKER):
        return stem[: -len(_OME_MARKER)]
    return stem


def filename_stem(name: str) -> str:
    """Strip the file extension (if any) and trailing ``.ome`` marker from ``name``."""
    return image_stem(Path(name).stem if "." in name else name)


def whole_part_rule(marker_id: str, text: str) -> ChannelRule:
    """Build a regex :class:`ChannelRule` matching ``text`` only as a separator-bounded
    whole name part (``-``, ``_``, ``.``, or space).

    Raises ``ValueError`` if ``text`` is empty after stripping separators.
    """
    core = text.strip(_PART_SEPARATORS)
    if not core:
        raise ValueError("channel text is empty once separators are removed")
    return ChannelRule(
        marker_id=marker_id,
        pattern=f"{_WHOLE_PART_PREFIX}{re.escape(core)}{_WHOLE_PART_SUFFIX}",
        is_regex=True,
    )


def whole_part_text(rule: ChannelRule) -> str | None:
    """The plain text of a rule built by :func:`whole_part_rule`, else None."""
    if not rule.is_regex:
        return None
    if not (
        rule.pattern.startswith(_WHOLE_PART_PREFIX)
        and rule.pattern.endswith(_WHOLE_PART_SUFFIX)
    ):
        return None
    inner = rule.pattern[len(_WHOLE_PART_PREFIX) : -len(_WHOLE_PART_SUFFIX)]
    text = re.sub(r"\\(.)", r"\1", inner)
    return text if text and re.escape(text) == inner else None


def rule_text(rule: ChannelRule) -> str:
    """The text a person typed for ``rule``: its plain text, else its pattern."""
    text = whole_part_text(rule)
    return rule.pattern if text is None else text


def field_key(
    stem: str, convention: ChannelConvention
) -> tuple[str, str | None] | None:
    """Return ``(field_name, marker_id_or_None)`` from ``stem`` under ``convention``, or
    ``None``.

    Ignores trailing ``.ome``, returns ``None`` for declared non-channel siblings or
    unmatched stems, cuts out the first matching rule's span and trims boundary
    separators (joining remaining sides with ``_``), and yields ``None`` as the
    marker when ``rule.names_stain`` is false.
    """
    stem = image_stem(stem)
    found = _channel_rule_span(stem, convention)
    if found is None:
        return None
    rule, start, end = found
    left = stem[:start].rstrip(_PART_SEPARATORS)
    right = stem[end:].lstrip(_PART_SEPARATORS)
    marker = rule.marker_id if rule.names_stain else None
    return "_".join(part for part in (left, right) if part), marker


def channel_rule_text(stem: str, convention: ChannelConvention) -> str | None:
    """Return the first matching rule's text span in ``stem`` (ignoring ``.ome``), or
    ``None`` for non-channel siblings or no match.
    """
    stem = image_stem(stem)
    found = _channel_rule_span(stem, convention)
    if found is None:
        return None
    _rule, start, end = found
    return stem[start:end]


def _channel_rule_span(
    stem: str, convention: ChannelConvention
) -> tuple[ChannelRule, int, int] | None:
    """The first rule, in rule order, that matches ``stem``, and where it matches."""
    if convention.matches_non_channel(stem):
        return None
    for rule in convention.rules:
        span = rule.span(stem)
        if span is not None:
            return rule, span[0], span[1]
    return None


def find_matching_rule(
    stem: str, convention: ChannelConvention
) -> ChannelRule | None:
    """Return the first rule in ``convention`` matching ``stem`` (ignoring ``.ome``), or
    ``None``.

    When ``convention.sibling_pattern`` is set, matches only the text matched by that
    suffix pattern (returning ``None`` if absent).
    """
    stem = image_stem(stem)
    if convention.sibling_pattern is not None:
        suffix = re.search(convention.sibling_pattern, stem)
        if suffix is None:
            return None
        stem = suffix.group(0)
    for rule in convention.rules:
        if rule.matches(stem):
            return rule
    return None


def match_convention(
    convention: ChannelConvention,
    filenames: tuple[str, ...],
    *,
    allow_duplicate_stains: bool = False,
) -> tuple[str | None, ...]:
    """Map ``filenames`` to parallel marker ids (or ``None``) under ``convention``.

    Skips declared non-channel siblings. Uses ``default_marker_by_index`` when
    ``rules`` is empty and ``sibling_pattern`` is set. Leaves ``names_stain=False``
    rules as ``None``. First file wins duplicate markers (later duplicates get
    ``None``) unless ``allow_duplicate_stains=True``.
    """
    results: list[str | None] = [None] * len(filenames)
    claimed_marker_ids: set[str] = set()

    for i, name in enumerate(filenames):
        stem = filename_stem(name)
        if convention.matches_non_channel(stem):
            continue
        rule = find_matching_rule(stem, convention)
        marker = rule.marker_id if rule is not None and rule.names_stain else None
        if not convention.rules and convention.sibling_pattern is not None:
            suffix = re.search(convention.sibling_pattern, stem)
            if suffix is not None:
                marker = (convention.default_marker_by_index or {}).get(
                    int(suffix.group(1))
                )
        if marker is not None and (
            allow_duplicate_stains or marker not in claimed_marker_ids
        ):
            results[i] = marker
            claimed_marker_ids.add(marker)

    return tuple(results)


def _name_parts(text: str) -> list[str]:
    return [part for part in re.split(r"[\-_. ]+", text) if part]


def _folded(text: str) -> str:
    return re.sub(r"[\-_. ]+", "", text).casefold()


# Cilium stains an image name may assert over a layout's guess. A tubulin
# modification is not a gene product, so a name stating one can only mean
# the stain. Every other cilium-body marker (ARL13B, IFT88, Smoothened,
# INPP5E) is a gene that cilia labs knock out and name images by:
# "IFT88_KO_Pos001" states a genotype, not an IFT88 stain.
_STAINS_AN_IMAGE_NAME_ASSERTS = frozenset({"acetylated-tubulin", "polyglutamylated-tubulin"})


def cilium_stains_named_in(image_name: str, library: MarkerLibrary) -> frozenset[str]:
    """Return bindable ``cilium-body`` marker ids matched in ``image_name`` by 1-to-3
    adjacent separator-split parts (ignoring case and ``-_. ``).
    """

    parts = _name_parts(image_name)
    runs = {
        "".join(parts[start : start + length]).casefold()
        for length in (1, 2, 3)
        for start in range(len(parts) - length + 1)
    }
    named: set[str] = set()
    for entry in library:
        if not entry.bindable or entry.category != "cilium-body":
            continue
        for text in (entry.display_name, *entry.aliases):
            if text and _folded(text) in runs:
                named.add(entry.marker_id)
                break
    return frozenset(named)


def _cilium_stain_the_image_name_states(
    convention: ChannelConvention,
    filenames: tuple[str, ...],
    matched: tuple[str | None, ...],
    library: MarkerLibrary,
) -> tuple[str | None, ...]:
    """Override a built-in layout's single cilium-body channel when the image name
    states one tubulin-modification stain (``_STAINS_AN_IMAGE_NAME_ASSERTS``).
    """

    cilium_channels = [
        index
        for index, marker in enumerate(matched)
        if marker is not None
        and (entry := library.get(marker)) is not None
        and entry.category == "cilium-body"
    ]
    if len(cilium_channels) != 1:
        return matched
    (channel,) = cilium_channels
    stem = filename_stem(filenames[channel])
    suffix = (
        None if convention.sibling_pattern is None
        else re.search(convention.sibling_pattern, stem)
    )
    image_name = stem if suffix is None else stem[: suffix.start()] + stem[suffix.end() :]
    named = cilium_stains_named_in(image_name, library)
    if len(named) != 1:
        return matched
    (stain,) = named
    if stain == matched[channel] or stain not in _STAINS_AN_IMAGE_NAME_ASSERTS:
        return matched
    return tuple(stain if index == channel else marker for index, marker in enumerate(matched))


def read_convention_stains(
    convention: ChannelConvention,
    filenames: tuple[str, ...],
    *,
    allow_duplicate_stains: bool = False,
) -> tuple[str | None, ...]:
    """Use user conventions verbatim. In built-ins, a named tubulin modification can
    override a single cilium stain. A sibling channel without a rule or index default
    clears positional measurement stains but leaves nuclear and cilium stains intact.
    """
    matched = match_convention(
        convention, filenames, allow_duplicate_stains=allow_duplicate_stains
    )
    if not convention.builtin:
        return matched
    library = local_declared_markers().library
    matched = _cilium_stain_the_image_name_states(convention, filenames, matched, library)
    if convention.sibling_pattern is None:
        return matched
    has_unplaced_channel = any(
        not convention.matches_non_channel(stem)
        and (suffix := re.search(convention.sibling_pattern, stem)) is not None
        and (
            find_matching_rule(stem, convention) is None
            if convention.rules
            else int(suffix.group(1)) not in (convention.default_marker_by_index or {})
        )
        for stem in map(filename_stem, filenames)
    )
    if not has_unplaced_channel:
        return matched
    return tuple(
        None if marker is not None and is_measurement_marker(marker, library) else marker
        for marker in matched
    )


@dataclass(frozen=True)
class ChannelRoleSuggestion:
    """Per-channel suggested marker ids (parallel to input filenames) and the
    ``convention_name`` that produced them.
    """

    roles: tuple[str | None, ...]
    convention_name: str


def suggest_channel_roles_for_filenames(
    filenames: tuple[str, ...],
    convention: ChannelConvention,
) -> ChannelRoleSuggestion:
    """Return a :class:`ChannelRoleSuggestion` wrapping :func:`read_convention_stains`
    for ``filenames`` and ``convention``.
    """

    matched = read_convention_stains(convention, filenames)
    return ChannelRoleSuggestion(roles=matched, convention_name=convention.name)
