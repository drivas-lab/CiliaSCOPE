"""YAML loaders for knowledge-pack catalog entries.

The loaders are strict: required fields must be present, unknown top-level
keys are rejected, and schema violations raise ``KnowledgeSchemaError`` with
the path and field named in the message.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml

from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.contracts.validators import require_bool, require_text
from ciliascope.knowledge.types import (
    VALIDITY_RULE_NAMES,
    ChannelConvention,
    ChannelRule,
    CohortPatternSpec,
    MeasurementProfilePreset,
    NonChannelPattern,
    PixelSizeCatalogEntry,
    SampleIdPatternSpec,
    ValidityRule,
    iter_cohort_template_fields,
)
from ciliascope.io.yaml_files import parse_yaml

_MARKER_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class KnowledgeSchemaError(Exception):
    """Raised when a knowledge-pack YAML violates its schema."""


_CHANNEL_CONVENTION_REQUIRED = frozenset(
    {
        "name",
        "display_name",
        "builtin",
        "vendor",
        "fov_separator",
        "sibling_pattern",
        "rules",
        "default_marker_by_index",
        "non_channel_patterns",
    }
)

_COHORT_PATTERNS_REQUIRED = frozenset({"patterns"})
_PIXEL_SIZE_CATALOG_REQUIRED = frozenset({"entries"})


def _load_mapping(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        # A file saved in a single-byte encoding rather than UTF-8. Unhandled
        # it escapes as UnicodeDecodeError, a ValueError rather than an
        # OSError, so it passes through every consumer's guard and surfaces as
        # a traceback that never names the file to fix.
        raise KnowledgeSchemaError(
            f"{path}: not valid UTF-8 (byte {err.object[err.start]:#04x} at "
            f"offset {err.start}); knowledge-pack files are read as UTF-8"
        ) from err
    except OSError as err:
        raise KnowledgeSchemaError(f"{path}: could not be read: {err}") from err
    try:
        raw = parse_yaml(text, source=path)
    except yaml.YAMLError as err:
        raise KnowledgeSchemaError(f"{path}: YAML parse error: {err}") from err
    if not isinstance(raw, dict):
        raise KnowledgeSchemaError(
            f"{path}: top-level YAML must be a mapping, got {type(raw).__name__}"
        )
    return raw


def _check_keys(path: Path, raw: dict[str, Any], required: frozenset[str]) -> None:
    missing = required - set(raw)
    if missing:
        raise KnowledgeSchemaError(f"{path}: missing required fields: {sorted(missing)}")
    extra = set(raw) - required
    if extra:
        raise KnowledgeSchemaError(f"{path}: unknown top-level keys: {sorted(extra)}")


def _optional_str(
    path: Path, raw: dict[str, Any], field: str, *, label: str | None = None
) -> str | None:
    display = label or field
    value = raw[field]
    if value is None:
        return None
    if not isinstance(value, str):
        raise KnowledgeSchemaError(f"{path}: {display} must be a string or null")
    return value


def _required_str(
    path: Path, raw: dict[str, Any], field: str, *, label: str | None = None
) -> str:
    display = label or field
    value = raw[field]
    if not isinstance(value, str):
        raise KnowledgeSchemaError(f"{path}: {display} must be a string")
    return value


_Checked = TypeVar("_Checked")


def _checked(
    path: Path, check: Callable[[object, str], _Checked], value: object, label: str
) -> _Checked:
    """Apply a shared contract validator, reporting failure against the file."""

    try:
        return check(value, label)
    except (TypeError, ValueError) as err:
        raise KnowledgeSchemaError(f"{path}: {err}") from err


def _required_marker_id(
    path: Path, raw: dict[str, Any], field: str, *, label: str
) -> str:
    marker_id = _checked(path, require_text, raw[field], label)
    if _MARKER_ID_PATTERN.fullmatch(marker_id) is None:
        raise KnowledgeSchemaError(
            f"{path}: {label} must be a lowercase-kebab marker_id "
            f"matching {_MARKER_ID_PATTERN.pattern!r}, got {marker_id!r}"
        )
    return marker_id


def _default_marker_index(path: Path, key: Any) -> int:
    if isinstance(key, bool):
        raise KnowledgeSchemaError(
            f"{path}: default_marker_by_index key {key!r} must be an integer"
        )
    if isinstance(key, int):
        return key
    if isinstance(key, str) and key.isdecimal():
        return int(key)
    raise KnowledgeSchemaError(
        f"{path}: default_marker_by_index key {key!r} must be an integer"
    )


def _compile_regex(path: Path, pattern: str, *, label: str) -> re.Pattern[str]:
    if not pattern.strip():
        raise KnowledgeSchemaError(f"{path}: {label} must be a non-empty regex")
    try:
        return re.compile(pattern)
    except re.error as err:
        raise KnowledgeSchemaError(f"{path}: {label} must be a valid regex: {err}") from err


def _first_capture_group_body(pattern: str) -> str | None:
    in_class = False
    escaped = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == "\\":
            escaped = True
            index += 1
            continue
        if char == "[":
            in_class = True
            index += 1
            continue
        if char == "]" and in_class:
            in_class = False
            index += 1
            continue
        if char != "(" or in_class:
            index += 1
            continue

        group_start = index + 1
        if pattern.startswith("?:", group_start):
            index += 3
            continue
        if pattern.startswith("?P<", group_start):
            name_end = pattern.find(">", group_start + 3)
            if name_end == -1:
                return None
            body_start = name_end + 1
        elif pattern.startswith("?", group_start):
            index += 2
            continue
        else:
            body_start = group_start
        return _capture_group_body_from(pattern, body_start)
    return None


def _capture_group_body_from(pattern: str, body_start: int) -> str | None:
    depth = 1
    in_class = False
    escaped = False
    index = body_start
    while index < len(pattern):
        char = pattern[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == "\\":
            escaped = True
            index += 1
            continue
        if char == "[":
            in_class = True
            index += 1
            continue
        if char == "]" and in_class:
            in_class = False
            index += 1
            continue
        if in_class:
            index += 1
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return pattern[body_start:index]
        index += 1
    return None


_DIGIT_CAPTURE_RE = re.compile(
    r"""
    (?:
        \\d
        |
        \[0-9\]
    )
    (?:
        \+
        |
        \{[1-9][0-9]*(?:,[1-9][0-9]*)?\}
    )?
    """,
    re.VERBOSE,
)


def _validate_numeric_first_capture_group(path: Path, pattern: str, *, label: str) -> None:
    body = _first_capture_group_body(pattern)
    if body is None or _DIGIT_CAPTURE_RE.fullmatch(body) is None:
        raise KnowledgeSchemaError(
            f"{path}: {label} first capture group must be the numeric channel index"
        )


def load_channel_convention_yaml(path: Path) -> ChannelConvention:
    """Parse one channel-convention YAML file."""
    raw = _load_mapping(path)
    _check_keys(path, raw, _CHANNEL_CONVENTION_REQUIRED)

    name = _required_str(path, raw, "name")
    display_name = _required_str(path, raw, "display_name")
    builtin = _checked(path, require_bool, raw["builtin"], "builtin")
    vendor = _optional_str(path, raw, "vendor")
    fov_separator = _optional_str(path, raw, "fov_separator")
    sibling_pattern = _optional_str(path, raw, "sibling_pattern")
    if sibling_pattern is not None:
        sibling_regex = _compile_regex(path, sibling_pattern, label="sibling_pattern")
        if sibling_regex.groups < 1:
            raise KnowledgeSchemaError(
                f"{path}: sibling_pattern must capture the channel index"
            )
        _validate_numeric_first_capture_group(
            path, sibling_pattern, label="sibling_pattern"
        )

    raw_rules = raw["rules"]
    if not isinstance(raw_rules, list):
        raise KnowledgeSchemaError(f"{path}: rules must be a list")
    rules: list[ChannelRule] = []
    for index, rule in enumerate(raw_rules):
        if not isinstance(rule, dict):
            raise KnowledgeSchemaError(f"{path}: rules[{index}] must be a mapping")
        required = {"marker_id", "pattern"}
        missing = required - set(rule)
        if missing:
            raise KnowledgeSchemaError(
                f"{path}: rules[{index}] missing fields: {sorted(missing)}"
            )
        extra = set(rule) - (required | {"is_regex"})
        if extra:
            raise KnowledgeSchemaError(
                f"{path}: rules[{index}] unknown fields: {sorted(extra)}"
            )
        # An absent is_regex means a literal pattern; an explicit null is refused.
        is_regex = _checked(
            path, require_bool, rule.get("is_regex", False), f"rules[{index}].is_regex"
        )
        rule_pattern = _checked(
            path, require_text, rule["pattern"], f"rules[{index}].pattern"
        )
        if is_regex:
            _compile_regex(path, rule_pattern, label=f"rules[{index}].pattern")
        rules.append(
            ChannelRule(
                marker_id=_required_marker_id(
                    path, rule, "marker_id", label=f"rules[{index}].marker_id"
                ),
                pattern=rule_pattern,
                is_regex=is_regex,
            )
        )

    raw_defaults = raw["default_marker_by_index"]
    if raw_defaults is None:
        default_marker_by_index = None
    elif isinstance(raw_defaults, dict):
        default_marker_by_index = {}
        for key, value in raw_defaults.items():
            index = _default_marker_index(path, key)
            if not isinstance(value, str):
                raise KnowledgeSchemaError(
                    f"{path}: default_marker_by_index[{key!r}] must be a string"
                )
            if _MARKER_ID_PATTERN.fullmatch(value) is None:
                raise KnowledgeSchemaError(
                    f"{path}: default_marker_by_index[{key!r}] must be a "
                    f"lowercase-kebab marker_id matching "
                    f"{_MARKER_ID_PATTERN.pattern!r}, got {value!r}"
                )
            default_marker_by_index[index] = value
    else:
        raise KnowledgeSchemaError(
            f"{path}: default_marker_by_index must be a mapping or null"
        )

    raw_non_channel_patterns = raw["non_channel_patterns"]
    if raw_non_channel_patterns is None:
        raw_non_channel_patterns = []
    if not isinstance(raw_non_channel_patterns, list):
        raise KnowledgeSchemaError(f"{path}: non_channel_patterns must be a list")
    non_channel_patterns: list[NonChannelPattern] = []
    for index, pattern in enumerate(raw_non_channel_patterns):
        if not isinstance(pattern, dict):
            raise KnowledgeSchemaError(
                f"{path}: non_channel_patterns[{index}] must be a mapping"
            )
        required = {"pattern", "category"}
        missing = required - set(pattern)
        if missing:
            raise KnowledgeSchemaError(
                f"{path}: non_channel_patterns[{index}] missing fields: "
                f"{sorted(missing)}"
            )
        extra = set(pattern) - required
        if extra:
            raise KnowledgeSchemaError(
                f"{path}: non_channel_patterns[{index}] unknown fields: "
                f"{sorted(extra)}"
            )
        raw_pattern = _checked(
            path,
            require_text,
            pattern["pattern"],
            f"non_channel_patterns[{index}].pattern",
        )
        _compile_regex(
            path,
            raw_pattern,
            label=f"non_channel_patterns[{index}].pattern",
        )
        try:
            non_channel_patterns.append(
                NonChannelPattern(
                    pattern=raw_pattern,
                    category=_required_str(
                        path,
                        pattern,
                        "category",
                        label=f"non_channel_patterns[{index}].category",
                    ),
                )
            )
        except ValueError as err:
            raise KnowledgeSchemaError(f"{path}: {err}") from err

    return ChannelConvention(
        name=name,
        display_name=display_name,
        builtin=builtin,
        vendor=vendor,
        fov_separator=fov_separator,
        sibling_pattern=sibling_pattern,
        rules=tuple(rules),
        default_marker_by_index=default_marker_by_index,
        non_channel_patterns=tuple(non_channel_patterns),
    )


def _optional_str_mapping(
    path: Path, raw: dict[str, Any], field: str, *, label: str
) -> dict[str, str]:
    """Parse an optional ``{str: str}`` mapping, treating absence/null as empty."""
    if field not in raw or raw[field] is None:
        return {}
    value = raw[field]
    if not isinstance(value, dict):
        raise KnowledgeSchemaError(f"{path}: {label} must be a mapping")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise KnowledgeSchemaError(f"{path}: {label} keys must be non-empty strings")
        if not isinstance(item, str) or not item.strip():
            raise KnowledgeSchemaError(
                f"{path}: {label}[{key!r}] must be a non-empty string"
            )
        result[key] = item
    return result


def _load_validity_rules(
    path: Path, index: int, raw_validity: Any
) -> dict[str, tuple[ValidityRule, ...]]:
    """Parse a pattern's ``validity`` block into per-field rule tuples.

    Each field maps to a non-empty list of rule mappings. A rule names its
    kind in ``rule`` and carries exactly the parameter that kind uses:
    ``junk_value`` a non-empty ``junk_values`` list, ``requires_pattern`` a
    valid ``pattern`` regex, ``equals_sample_id`` nothing further. Any other
    key on a rule is a schema error, so a misfiled parameter is caught here
    rather than silently ignored.
    """
    if not isinstance(raw_validity, dict):
        raise KnowledgeSchemaError(
            f"{path}: patterns[{index}].validity must be a mapping"
        )
    result: dict[str, tuple[ValidityRule, ...]] = {}
    for target, raw_rules in raw_validity.items():
        if not isinstance(target, str) or not target.strip():
            raise KnowledgeSchemaError(
                f"{path}: patterns[{index}].validity keys must be non-empty strings"
            )
        if not isinstance(raw_rules, list) or not raw_rules:
            raise KnowledgeSchemaError(
                f"{path}: patterns[{index}].validity[{target!r}] must be a "
                "non-empty list of rules"
            )
        rules: list[ValidityRule] = []
        for r_index, raw_rule in enumerate(raw_rules):
            label = f"patterns[{index}].validity[{target!r}][{r_index}]"
            if not isinstance(raw_rule, dict):
                raise KnowledgeSchemaError(f"{path}: {label} must be a mapping")
            if "rule" not in raw_rule:
                raise KnowledgeSchemaError(f"{path}: {label} missing 'rule'")
            rule_name = raw_rule["rule"]
            if rule_name not in VALIDITY_RULE_NAMES:
                raise KnowledgeSchemaError(
                    f"{path}: {label}.rule {rule_name!r} must be one of "
                    f"{list(VALIDITY_RULE_NAMES)}"
                )
            allowed_keys = {"rule"}
            junk_values: frozenset[str] = frozenset()
            pattern_value: str | None = None
            if rule_name == "junk_value":
                allowed_keys = {"rule", "junk_values"}
                raw_junk = raw_rule.get("junk_values")
                if not isinstance(raw_junk, list) or not raw_junk:
                    raise KnowledgeSchemaError(
                        f"{path}: {label}.junk_values must be a non-empty list "
                        "of strings"
                    )
                for entry in raw_junk:
                    if not isinstance(entry, str) or not entry.strip():
                        raise KnowledgeSchemaError(
                            f"{path}: {label}.junk_values entries must be "
                            "non-empty strings"
                        )
                junk_values = frozenset(raw_junk)
            elif rule_name == "requires_pattern":
                allowed_keys = {"rule", "pattern"}
                pattern_value = raw_rule.get("pattern")
                if not isinstance(pattern_value, str) or not pattern_value.strip():
                    raise KnowledgeSchemaError(
                        f"{path}: {label}.pattern must be a non-empty regex"
                    )
                _compile_regex(path, pattern_value, label=f"{label}.pattern")
            extra = set(raw_rule) - allowed_keys
            if extra:
                raise KnowledgeSchemaError(
                    f"{path}: {label} unknown fields: {sorted(extra)}"
                )
            rules.append(
                ValidityRule(
                    rule=rule_name, junk_values=junk_values, pattern=pattern_value
                )
            )
        result[target] = tuple(rules)
    return result


def load_cohort_patterns_yaml(
    path: Path, *, spec_cls: type[CohortPatternSpec] = CohortPatternSpec
) -> tuple[CohortPatternSpec, ...]:
    """Parse one cohort-pattern YAML file.

    ``spec_cls`` selects the pattern type each entry is built as, which
    decides the legal target fields: the default :class:`CohortPatternSpec`
    for a folder-name pattern, :class:`SampleIdPatternSpec` for a sample-id
    pattern that may target the identity fields. A sample-id pattern may also
    carry a ``validity`` block naming the rules under which the recipe
    supersedes a recorded value; a folder-name pattern may not, because it
    does not supersede recorded identity, so ``validity`` there is an unknown
    key.
    """
    allow_validity = issubclass(spec_cls, SampleIdPatternSpec)
    raw = _load_mapping(path)
    _check_keys(path, raw, _COHORT_PATTERNS_REQUIRED)
    raw_patterns = raw["patterns"]
    if not isinstance(raw_patterns, list):
        raise KnowledgeSchemaError(f"{path}: patterns must be a list")

    patterns: list[CohortPatternSpec] = []
    for index, pattern in enumerate(raw_patterns):
        if not isinstance(pattern, dict):
            raise KnowledgeSchemaError(f"{path}: patterns[{index}] must be a mapping")
        required = {"name", "regex"}
        allowed = required | {"fields", "derived"}
        if allow_validity:
            allowed = allowed | {"validity"}
        missing = required - set(pattern)
        if missing:
            raise KnowledgeSchemaError(
                f"{path}: patterns[{index}] missing fields: {sorted(missing)}"
            )
        extra = set(pattern) - allowed
        if extra:
            raise KnowledgeSchemaError(
                f"{path}: patterns[{index}] unknown fields: {sorted(extra)}"
            )
        regex = _required_str(path, pattern, "regex", label=f"patterns[{index}].regex")
        compiled = _compile_regex(path, regex, label=f"patterns[{index}].regex")
        field_map = _optional_str_mapping(
            path, pattern, "fields", label=f"patterns[{index}].fields"
        )
        for target, capture in field_map.items():
            if capture not in compiled.groupindex:
                raise KnowledgeSchemaError(
                    f"{path}: patterns[{index}].fields[{target!r}] names capture "
                    f"{capture!r}, which is not a named group in the regex"
                )
        derived = _optional_str_mapping(
            path, pattern, "derived", label=f"patterns[{index}].derived"
        )
        for target, template in derived.items():
            try:
                referenced = tuple(iter_cohort_template_fields(template))
            except ValueError as err:
                raise KnowledgeSchemaError(
                    f"{path}: patterns[{index}].derived[{target!r}] {err}"
                ) from err
            for capture in referenced:
                if capture not in compiled.groupindex:
                    raise KnowledgeSchemaError(
                        f"{path}: patterns[{index}].derived[{target!r}] template "
                        f"references capture {capture!r}, which is not a named "
                        "group in the regex"
                    )
        kwargs: dict[str, Any] = {
            "name": _required_str(
                path, pattern, "name", label=f"patterns[{index}].name"
            ),
            "regex": regex,
            "field_map": field_map,
            "derived": derived,
        }
        if allow_validity:
            kwargs["validity_rules"] = (
                _load_validity_rules(path, index, pattern["validity"])
                if "validity" in pattern
                else {}
            )
        try:
            patterns.append(spec_cls(**kwargs))
        except ValueError as err:
            raise KnowledgeSchemaError(f"{path}: patterns[{index}] {err}") from err
    return tuple(patterns)


def load_sample_id_patterns_yaml(path: Path) -> tuple[SampleIdPatternSpec, ...]:
    """Parse one sample-id pattern YAML file.

    Same schema as a folder-name pattern file, but each entry may target the
    identity fields, so the entries are built as :class:`SampleIdPatternSpec`.
    """
    return load_cohort_patterns_yaml(path, spec_cls=SampleIdPatternSpec)  # type: ignore[return-value]


def load_pixel_size_catalog_yaml(path: Path) -> tuple[PixelSizeCatalogEntry, ...]:
    """Parse one catalog YAML file of typical pixel sizes."""
    raw = _load_mapping(path)
    _check_keys(path, raw, _PIXEL_SIZE_CATALOG_REQUIRED)
    raw_entries = raw["entries"]
    if not isinstance(raw_entries, list):
        raise KnowledgeSchemaError(f"{path}: entries must be a list")

    entries: list[PixelSizeCatalogEntry] = []
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            raise KnowledgeSchemaError(f"{path}: entries[{index}] must be a mapping")
        required = {"value_um", "tooltip"}
        missing = required - set(entry)
        if missing:
            raise KnowledgeSchemaError(
                f"{path}: entries[{index}] missing fields: {sorted(missing)}"
            )
        extra = set(entry) - required
        if extra:
            raise KnowledgeSchemaError(
                f"{path}: entries[{index}] unknown fields: {sorted(extra)}"
            )
        raw_value = entry["value_um"]
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            raise KnowledgeSchemaError(
                f"{path}: entries[{index}].value_um must be a number"
            )
        if not math.isfinite(float(raw_value)) or float(raw_value) <= 0:
            raise KnowledgeSchemaError(
                f"{path}: entries[{index}].value_um must be a positive finite number"
            )
        entries.append(
            PixelSizeCatalogEntry(
                pixel_size_um=float(raw_value),
                tooltip=_required_str(
                    path, entry, "tooltip", label=f"entries[{index}].tooltip"
                ),
            )
        )
    return tuple(entries)


_MEASUREMENT_PROFILE_PRESET_REQUIRED = frozenset(
    {
        "name",
        "title",
        "summary",
        "status",
        "caveat",
    }
)


def load_measurement_profile_preset_yaml(path: Path) -> MeasurementProfilePreset:
    """Load one named measurement-profile preset.

    A preset file is an ordinary measurement profile with one added
    top-level ``preset`` mapping carrying the name it is selected by and
    the caveats a reader needs. Keeping both in one file means the same
    path can be passed to ``--profile`` directly, and the ``preset``
    block does not reach ``MeasurementProfile`` so it cannot perturb the
    fingerprint that identifies the measurements.
    """

    raw = _load_mapping(path)
    if "preset" not in raw:
        raise KnowledgeSchemaError(
            f"{path}: measurement-profile preset must declare a 'preset' mapping; "
            "a profile without one is a plain profile and is selected by path"
        )
    block = raw.pop("preset")
    if not isinstance(block, dict):
        raise KnowledgeSchemaError(
            f"{path}: preset must be a mapping, got {type(block).__name__}"
        )
    _check_keys(path, block, _MEASUREMENT_PROFILE_PRESET_REQUIRED)
    try:
        profile = MeasurementProfile.from_dict(raw)
    except (ValueError, TypeError, KeyError) as err:
        raise KnowledgeSchemaError(f"{path}: {err}") from err
    try:
        return MeasurementProfilePreset(
            name=_checked(path, require_text, block["name"], "preset.name"),
            title=_checked(path, require_text, block["title"], "preset.title"),
            summary=_checked(path, require_text, block["summary"], "preset.summary"),
            status=_checked(path, require_text, block["status"], "preset.status"),
            caveat=_checked(path, require_text, block["caveat"], "preset.caveat"),
            profile=profile,
            source_path=path,
        )
    except (ValueError, TypeError) as err:
        raise KnowledgeSchemaError(f"{path}: {err}") from err
