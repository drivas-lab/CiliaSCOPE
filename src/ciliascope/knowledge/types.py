"""Unified type definitions for the knowledge pack.

The channel-convention type carries both filename-to-marker rules used
by the marker-assignment UI and sibling-discovery patterns used by
folder loaders. A convention without a sibling pattern is
marker-inference only: the loader cannot enumerate channel siblings
from it.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.knowledge.markers import UNKNOWN_STAIN_MARKER_ID

_TEMPLATE_FORMATTER = string.Formatter()


def _validate_template_field(template: str, field_name: str, conversion, format_spec) -> None:
    """Reject anything but a bare ``{name}`` substitution in a derived template.

    A derived-field template is a deliberately restricted ``str.format``
    string: only plain capture-group substitutions are allowed. Format specs
    (``{x:>5}``), conversions (``{x!r}``), attribute or index access
    (``{x.y}``, ``{x[0]}``), and positional or auto-numbered fields (``{}``,
    ``{0}``) are rejected so a recipe template cannot reach past simple token
    substitution into ``str.format``'s richer evaluation surface.
    """
    if conversion is not None or format_spec:
        raise ValueError(
            f"derived template {template!r} uses a format spec or conversion; "
            "only bare {name} capture substitutions are allowed"
        )
    if not field_name or not field_name.isidentifier():
        raise ValueError(
            f"derived template {template!r} references {field_name!r}, which is "
            "not a bare capture-group name"
        )


def iter_cohort_template_fields(template: str) -> Iterator[str]:
    """Yield each capture-group name a derived-field template references.

    Validates template syntax (see :func:`_validate_template_field`) and
    yields the referenced names so a caller can confirm each names a real
    regex capture group. Raises ``ValueError`` on a malformed template.
    """
    for _literal, field_name, format_spec, conversion in _TEMPLATE_FORMATTER.parse(
        template
    ):
        if field_name is None:
            continue
        _validate_template_field(template, field_name, conversion, format_spec)
        yield field_name


def render_cohort_template(template: str, values: Mapping[str, str]) -> str | None:
    """Render a derived-field template against captured group values.

    Returns the rendered string, or ``None`` when the template references a
    capture that did not participate in this match (an optional group in an
    alternation), so no half-built value is ever fabricated. Raises
    ``ValueError`` for a malformed template, under the same syntax contract
    :func:`iter_cohort_template_fields` enforces.
    """
    rendered: list[str] = []
    for literal, field_name, format_spec, conversion in _TEMPLATE_FORMATTER.parse(
        template
    ):
        rendered.append(literal)
        if field_name is None:
            continue
        _validate_template_field(template, field_name, conversion, format_spec)
        if field_name not in values:
            return None
        rendered.append(values[field_name])
    return "".join(rendered)

_NON_CHANNEL_CATEGORIES = frozenset({"composite", "preview", "mosaic"})


@dataclass(frozen=True)
class ChannelRule:
    """One filename pattern to marker_id mapping within a convention."""

    marker_id: str
    pattern: str
    is_regex: bool = False

    def span(self, stem: str) -> tuple[int, int] | None:
        """Where in ``stem`` this rule matches, ignoring case, or ``None``.

        A regex rule reports the span of its first search hit; a plain rule
        reports the first occurrence of its text. The span is what a folder
        survey cuts out of a file name to find the image the file belongs to.
        """
        if self.is_regex:
            hit = re.search(self.pattern, stem, flags=re.IGNORECASE)
            return None if hit is None else hit.span()
        start = stem.lower().find(self.pattern.lower())
        if start < 0:
            return None
        return start, start + len(self.pattern)

    def matches(self, stem: str) -> bool:
        return self.span(stem) is not None

    @property
    def names_stain(self) -> bool:
        """Whether a file this rule matches has its stain read from the name.

        A rule whose marker is the unknown stain marks a channel whose stain
        differs from image to image, as the target channel of a screen does:
        the text says the file is a channel of its image, and its stain is
        named per image. Such a rule groups the file into its image, gives it
        no stain, and claims no stain another file of the image could repeat.
        """
        return self.marker_id != UNKNOWN_STAIN_MARKER_ID


@dataclass(frozen=True)
class NonChannelPattern:
    """A regex pattern matching sibling files that are not channel data."""

    pattern: str
    category: str

    def __post_init__(self) -> None:
        if self.category not in _NON_CHANNEL_CATEGORIES:
            raise ValueError(
                f"non-channel category {self.category!r} not in "
                f"{sorted(_NON_CHANNEL_CATEGORIES)}"
            )


@dataclass(frozen=True)
class ChannelConvention:
    """A named marker-assignment and sibling-discovery convention."""

    name: str
    display_name: str = ""
    builtin: bool = False
    vendor: str | None = None
    fov_separator: str | None = None
    sibling_pattern: str | None = None
    rules: tuple[ChannelRule, ...] = ()
    default_marker_by_index: dict[int, str] | None = None
    non_channel_patterns: tuple[NonChannelPattern, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)

    def matches_non_channel(self, stem: str) -> bool:
        """Return True if ``stem`` matches a declared non-channel pattern.

        Non-channel patterns name siblings that are not measurement channels:
        the RGB overlay an Analyzer writes, a downsampled preview copy, a
        mosaic. Callers that group or classify channels skip these so an
        overlay never counts as a channel and never vetoes a convention that
        otherwise classifies the real channels.
        """
        return any(
            re.search(pattern.pattern, stem) is not None
            for pattern in self.non_channel_patterns
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "display_name": self.display_name,
            "builtin": self.builtin,
            "vendor": self.vendor,
            "fov_separator": self.fov_separator,
            "sibling_pattern": self.sibling_pattern,
            "rules": [
                {
                    "marker_id": r.marker_id,
                    "pattern": r.pattern,
                    "is_regex": r.is_regex,
                }
                if r.is_regex
                else {"marker_id": r.marker_id, "pattern": r.pattern}
                for r in self.rules
            ],
            "default_marker_by_index": self.default_marker_by_index,
            "non_channel_patterns": [
                {"pattern": p.pattern, "category": p.category}
                for p in self.non_channel_patterns
            ],
        }
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChannelConvention:
        rules = tuple(
            ChannelRule(
                marker_id=r["marker_id"],
                pattern=r["pattern"],
                is_regex=bool(r.get("is_regex", False)),
            )
            for r in data.get("rules", ())
        )
        raw_defaults = data.get("default_marker_by_index")
        defaults = (
            None
            if raw_defaults is None
            else {int(k): str(v) for k, v in raw_defaults.items()}
        )
        non_channel_patterns = tuple(
            NonChannelPattern(pattern=p["pattern"], category=p["category"])
            for p in data.get("non_channel_patterns", ())
        )
        return cls(
            name=data["name"],
            display_name=data.get("display_name", data["name"]),
            builtin=bool(data.get("builtin", False)),
            vendor=data.get("vendor"),
            fov_separator=data.get("fov_separator"),
            sibling_pattern=data.get("sibling_pattern"),
            rules=rules,
            default_marker_by_index=defaults,
            non_channel_patterns=non_channel_patterns,
        )


COHORT_PATTERN_TARGET_FIELDS: frozenset[str] = frozenset(
    {
        "cell_line",
        "protocol",
        "microscope",
        "objective",
        "acquisition_date",
        "condition",
        "replicate",
        "position",
        "glucose_mM",
        "insulin_nM",
    }
)
"""Package metadata fields a folder-name recipe may fill.

These are the editable cohort and sample-metadata fields the loader form
exposes. Identity fields (``sample_id``, ``slide_id``, ``experiment_id``)
and ``annotator`` are deliberately excluded: identity comes from sample-
identity parsing and the annotator setting, not from a folder-name recipe.
A recipe targeting anything outside this set is a configuration error."""


SAMPLE_ID_PATTERN_TARGET_FIELDS: frozenset[str] = COHORT_PATTERN_TARGET_FIELDS | {
    "slide_id",
    "experiment_id",
}
"""Fields a sample-id recipe may fill, adding the two identity fields.

A sample-id recipe reads split metadata out of the canonical sample id, so it
may set ``slide_id`` and ``experiment_id``, the very fields a folder-name
recipe is forbidden from touching. Deriving identity from the sample id is what
the folder-name exclusion defers to, not a relaxation of it: the two surfaces
stay distinct and the folder-name target set is unchanged."""


@dataclass(frozen=True)
class CohortPatternSpec:
    """One folder-name pattern for cohort-metadata extraction.

    ``field_map`` maps a target metadata field to the regex capture-group
    name that supplies its value. When empty, the parser keys the match by
    capture-group name directly.

    ``derived`` maps a target metadata field to a template string that
    *synthesizes* its value from one or more captured tokens. For example
    ``condition: "glucose{glucose_mM}mM_insulin{insulin_nM}nM"`` builds a
    single consistent grouping label from the captured doses, so every
    folder in a batch yields the same condition string instead of each
    annotator typing their own. A template may reference any capture group
    in ``regex`` (whether or not ``field_map`` routes it), which is the
    consumer for captures that ``field_map`` leaves unmapped. A target may
    appear in ``field_map`` or ``derived`` but not both: a field cannot be
    both lifted verbatim and synthesized.
    """

    name: str
    regex: str
    field_map: Mapping[str, str] = field(default_factory=dict)
    derived: Mapping[str, str] = field(default_factory=dict)

    # The fields a recipe of this kind may target. The folder-name path uses the
    # base set (identity fields excluded); a subclass widens it for a surface
    # that legitimately owns identity, without touching this default.
    _ALLOWED_TARGETS: ClassVar[frozenset[str]] = COHORT_PATTERN_TARGET_FIELDS

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_map", dict(self.field_map))
        object.__setattr__(self, "derived", dict(self.derived))
        for target, capture in self.field_map.items():
            if target not in self._ALLOWED_TARGETS:
                raise ValueError(
                    f"fields target {target!r} is not a valid target field for "
                    f"this pattern; valid targets are "
                    f"{sorted(self._ALLOWED_TARGETS)}"
                )
            if not isinstance(capture, str) or not capture.strip():
                raise ValueError(f"fields[{target!r}] must be a non-empty string")
        for target, template in self.derived.items():
            if target not in self._ALLOWED_TARGETS:
                raise ValueError(
                    f"derived target {target!r} is not a valid target field for "
                    f"this pattern; valid targets are "
                    f"{sorted(self._ALLOWED_TARGETS)}"
                )
            if not isinstance(template, str) or not template.strip():
                raise ValueError(f"derived[{target!r}] must be a non-empty string")
            if target in self.field_map:
                raise ValueError(
                    f"target {target!r} appears in both fields and derived; a "
                    "field is either lifted verbatim from a capture or "
                    "synthesized by a derived template, not both"
                )
            # Validate template syntax up front so a malformed template fails
            # at construction. Whether each referenced capture is a real named
            # group is checked against the compiled regex in yaml_io, mirroring
            # how field_map capture references are validated there.
            for _ in iter_cohort_template_fields(template):
                pass


_VALIDITY_WHITESPACE = re.compile(r"\s+")


def _normalize_validity_value(value: str) -> str:
    """Case- and whitespace-fold a value for junk-list comparison.

    ``8 Chamber Well  Slide`` (double space) and ``8 Chamber well slide 1``
    (mixed case) are the same consumable description written inconsistently;
    folding collapses those variants onto one key.
    """

    return _VALIDITY_WHITESPACE.sub(" ", value).strip().casefold()


VALIDITY_RULE_NAMES: tuple[str, ...] = (
    "equals_sample_id",
    "junk_value",
    "requires_pattern",
)
"""The declared validity-rule kinds a recipe may attach to a field."""


@dataclass(frozen=True)
class ValidityRule:
    """Declares when a recorded value for a field is invalid as an identity.

    A recipe may supersede a recorded value only where a rule flags it. Rules
    are declarative so they travel in the recipe file beside the recipe that
    supplies the replacement.

    - ``equals_sample_id`` flags a value that merely copies the canonical
      sample id, so the grouping key is degenerate.
    - ``junk_value`` flags a value whose normalized form is on ``junk_values``,
      the closed set of consumable descriptions (``8 Chamber Well Slide``)
      and placeholders (``X``) that name no container identity.
    - ``requires_pattern`` flags a value that does not match ``pattern``, i.e.
      does not parse as an identity of the expected shape.
    """

    rule: Literal["equals_sample_id", "junk_value", "requires_pattern"]
    junk_values: frozenset[str] = frozenset()
    pattern: str | None = None

    def flags(self, value: str, sample_id: str) -> bool:
        if self.rule == "equals_sample_id":
            return value == sample_id
        if self.rule == "junk_value":
            return _normalize_validity_value(value) in {
                _normalize_validity_value(v) for v in self.junk_values
            }
        if self.rule == "requires_pattern":
            if self.pattern is None:
                return False
            return re.fullmatch(self.pattern, value) is None
        return False


@dataclass(frozen=True)
class SampleIdPatternSpec(CohortPatternSpec):
    """A recipe that reads split metadata out of a canonical sample id.

    Structurally identical to :class:`CohortPatternSpec` (same regex, field
    map, and derived templates), but it may target the identity fields
    ``slide_id`` and ``experiment_id``. It is applied to the sample id rather
    than a folder name, so identity comes from the sample-identity parse the
    folder-name exclusion defers to.

    ``validity_rules`` maps a target field to the rules under which the recipe
    may supersede a *recorded* value for it (see :class:`ValidityRule`). The
    junk-slide list and identity patterns that gate a supersession live here,
    beside the recipe that supplies the replacement, rather than in the code
    that runs the repair. A rule may only target a field the recipe actually
    produces: a rule for a field the recipe neither lifts nor derives can
    never fire, so it is rejected as a configuration error.
    """

    validity_rules: Mapping[str, tuple[ValidityRule, ...]] = field(default_factory=dict)

    _ALLOWED_TARGETS: ClassVar[frozenset[str]] = SAMPLE_ID_PATTERN_TARGET_FIELDS

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "validity_rules",
            {field_name: tuple(rules) for field_name, rules in self.validity_rules.items()},
        )
        produced = set(self.field_map) | set(self.derived)
        for target in self.validity_rules:
            if target not in produced:
                raise ValueError(
                    f"validity rule targets {target!r}, which the recipe neither "
                    f"lifts as a field nor derives; a validity rule may only "
                    f"target a field the recipe produces (one of {sorted(produced)})"
                )


@dataclass(frozen=True)
class PixelSizeCatalogEntry:
    """One typical pixel size and, as ``tooltip``, the imaging setup it is typical of."""

    pixel_size_um: float
    tooltip: str


# What a preset's estimator picks and parameters rest on.
#
# ``calibrated`` means every estimator the preset selects is bound by an
# enforced analytical claim and every parameter it passes traces to a
# calibrated value. It does not mean every column is free of caveats.
# The preset's own ``caveat`` text states what a reader still has to
# know.
#
# ``exploratory`` means at least one estimator pick or parameter is
# unsettled, so numbers from the preset are for seeing the panel rather
# than for reporting.
MEASUREMENT_PROFILE_PRESET_STATUSES: tuple[str, ...] = ("calibrated", "exploratory")


@dataclass(frozen=True)
class MeasurementProfilePreset:
    """A measurement profile packaged under a stable name, with its caveats.

    ``name`` is the stable key a caller selects the preset by; it is
    what reaches a run record, so it does not change once it is in use.
    ``profile`` is the parsed profile itself, so a malformed preset
    fails at load rather than at measurement time, and ``source_path``
    is the file it came from, suitable for ``--profile``.

    ``caveat`` is required and non-empty for every preset regardless of
    status. A preset with nothing worth saying about it does not exist:
    the estimator picks, the accepted parentage, and the parameter
    provenance always constrain what its numbers mean, and a consumer
    that shows the title without the caveat is hiding that.
    """

    name: str
    title: str
    summary: str
    status: str
    caveat: str
    profile: MeasurementProfile
    source_path: Path

    def __post_init__(self) -> None:
        for field_name in ("name", "title", "summary", "caveat"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"measurement profile preset {field_name} must be a "
                    "non-empty string"
                )
        if self.status not in MEASUREMENT_PROFILE_PRESET_STATUSES:
            raise ValueError(
                "measurement profile preset status must be one of "
                f"{MEASUREMENT_PROFILE_PRESET_STATUSES}, got {self.status!r}"
            )
        if not isinstance(self.profile, MeasurementProfile):
            raise TypeError(
                "measurement profile preset profile must be a "
                f"MeasurementProfile, got {type(self.profile).__name__}"
            )
        if self.name != self.profile.profile_id:
            raise ValueError(
                f"measurement profile preset name {self.name!r} does not match "
                f"its profile_id {self.profile.profile_id!r}; the preset key "
                "and the fingerprinted profile identity must agree so a run "
                "record naming one names the other"
            )
