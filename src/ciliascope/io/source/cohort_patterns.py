"""First-match regex parsers mapping folder names and sample ids to cohort metadata.

Evaluates user patterns before knowledge-pack recipes, producing :class:`CohortMatch`
objects for ``folder_name`` and ``folder_name_recipe_derived`` metadata
pre-population.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ciliascope.knowledge.registry import load_cohort_patterns, load_sample_id_patterns
from ciliascope.knowledge.types import render_cohort_template

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ciliascope.knowledge.types import ValidityRule


@dataclass(frozen=True)
class CohortMatch:
    """Matched pattern name, mapped ``fields``, ``unmapped_captures``,
    template-synthesized ``derived_fields``, and (for sample-id recipes) per-field
    ``validity_rules``.
    """

    pattern_name: str
    fields: dict[str, str]
    unmapped_captures: dict[str, str] = field(default_factory=dict)
    derived_fields: dict[str, str] = field(default_factory=dict)
    validity_rules: "Mapping[str, tuple[ValidityRule, ...]]" = field(
        default_factory=dict
    )


# Each entry is (pattern name, compiled regex, field_map, derived,
# validity_rules). ``field_map`` maps a target metadata field to the
# capture-group name supplying it; an empty map means a regex-only entry
# whose match is keyed by capture-group name directly.
# ``derived`` maps a target metadata field to a template string synthesizing
# its value from captured tokens. ``validity_rules`` is the recipe's per-field
# supersession rules, empty for a folder-name spec.
_CompiledPattern = tuple[
    str,
    re.Pattern[str],
    dict[str, str],
    dict[str, str],
    "Mapping[str, tuple[ValidityRule, ...]]",
]
_compiled_cache: list[_CompiledPattern] = []
_sample_id_compiled_cache: list[_CompiledPattern] = []


def _compile_specs(specs) -> list[_CompiledPattern]:
    """Compile specs into (name, regex, field_map, derived, validity) tuples."""
    return [
        (
            spec.name,
            re.compile(spec.regex),
            dict(spec.field_map),
            dict(spec.derived),
            dict(getattr(spec, "validity_rules", {})),
        )
        for spec in specs
    ]


def _load_patterns() -> list[_CompiledPattern]:
    if _compiled_cache:
        return _compiled_cache
    # Build into a local list and only commit to the module-level cache
    # on full success. A malformed regex partway through the YAML would
    # otherwise leave the cache half-populated, and the next call would
    # see the truncated list and skip reload.
    built = _compile_specs(load_cohort_patterns())
    _compiled_cache.extend(built)
    return _compiled_cache


def _load_sample_id_patterns() -> list[_CompiledPattern]:
    if _sample_id_compiled_cache:
        return _sample_id_compiled_cache
    built = _compile_specs(load_sample_id_patterns())
    _sample_id_compiled_cache.extend(built)
    return _sample_id_compiled_cache


def _project_match(
    match: re.Match[str],
    field_map: dict[str, str],
    *,
    empty_map_is_legacy: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    """Split participating regex captures into ``(fields, unmapped_captures)`` via
    ``field_map``.

    When ``field_map`` is empty, exports raw captures as ``fields`` if
    ``empty_map_is_legacy=True`` (folder names) or puts all captures into
    ``unmapped_captures`` if ``False`` (sample ids). Excludes ``None`` captures.
    """
    groups = {name: value for name, value in match.groupdict().items() if value is not None}
    if not field_map and empty_map_is_legacy:
        return dict(groups), {}
    fields: dict[str, str] = {}
    mapped_captures: set[str] = set()
    for target, capture in field_map.items():
        if capture in groups:
            fields[target] = groups[capture]
            mapped_captures.add(capture)
    unmapped = {
        name: value for name, value in groups.items() if name not in mapped_captures
    }
    return fields, unmapped


def _evaluate_derived(
    match: re.Match[str], derived: dict[str, str]
) -> dict[str, str]:
    """Render ``derived`` templates against all participating captures, omitting any
    template that references a missing capture.
    """
    if not derived:
        return {}
    groups = {
        name: value for name, value in match.groupdict().items() if value is not None
    }
    result: dict[str, str] = {}
    for target, template in derived.items():
        rendered = render_cohort_template(template, groups)
        if rendered is not None:
            result[target] = rendered
    return result


def parse_folder_name(
    folder: str,
    *,
    user_patterns: tuple[tuple[str, str], ...] = (),
) -> CohortMatch | None:
    """Match ``folder`` at start (``re.match``) against ``user_patterns``
    (capture-named) then knowledge-pack patterns, returning the first
    :class:`CohortMatch` or ``None``.

    Raises ``re.error`` if a user pattern fails to compile.
    """

    if not folder:
        return None
    # User-registered patterns are regex-only (no field_map and no derived
    # templates), so they keep the capture-name behavior.
    compiled_user_patterns: list[_CompiledPattern] = []
    for name, regex in user_patterns:
        compiled_user_patterns.append((name, re.compile(regex), {}, {}, {}))
    for name, regex, field_map, derived, _validity in (
        *compiled_user_patterns,
        *_load_patterns(),
    ):
        match = regex.match(folder)
        if match is not None:
            fields, unmapped = _project_match(match, field_map)
            return CohortMatch(
                pattern_name=name,
                fields=fields,
                unmapped_captures=unmapped,
                derived_fields=_evaluate_derived(match, derived),
            )
    return None


def parse_sample_id(sample_id: str) -> CohortMatch | None:
    """Match ``sample_id`` at start (``re.match``) against overlay sample-id recipes,
    returning the first :class:`CohortMatch` with ``validity_rules`` or ``None``.

    Unlike :func:`parse_folder_name`, an empty ``field_map`` leaves raw captures in
    ``unmapped_captures`` for derived templates instead of exporting them.
    """
    if not sample_id:
        return None
    for name, regex, field_map, derived, validity_rules in _load_sample_id_patterns():
        match = regex.match(sample_id)
        if match is not None:
            fields, unmapped = _project_match(
                match, field_map, empty_map_is_legacy=False
            )
            return CohortMatch(
                pattern_name=name,
                fields=fields,
                unmapped_captures=unmapped,
                derived_fields=_evaluate_derived(match, derived),
                validity_rules=dict(validity_rules),
            )
    return None
