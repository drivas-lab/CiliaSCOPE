"""Validity-gated repair of a package's split metadata from its sample id.

Fills absent split-metadata fields from a sample-id recipe and supersedes a
*recorded* value only where that value fails a declared validity rule: a slide
id that merely copies the sample id, a value on a closed junk list, or a value
that fails a declared identity pattern. Every supersession is logged with the
recorded value, the recipe that supplied the replacement, and the rule that
fired, so the recorded value is preserved rather than silently dropped and the
change is auditable and reversible before a re-freeze.

The recipe match is supplied by the caller as a ``derive`` callable, so this
layer does no regex matching or knowledge-pack loading itself and is exercised
directly against recorded/derived value pairs. The validity rules that gate a
supersession travel with the recipe on the :class:`RecipeDerivation` it
returns, so the junk-slide list and identity patterns are stated beside the
recipe rather than supplied separately by the caller; the declarative
:class:`ValidityRule` type is defined with the recipe schema in
``ciliascope.knowledge.types`` and re-exported here. Verbatim captures are
attributed to the ``filename_regex`` source; values a recipe synthesized from
several captures are attributed to ``folder_name_recipe_derived``. Both name
the producing recipe in ``source_recipe_id``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from ciliascope.knowledge.types import ValidityRule

_VERBATIM_SOURCE = "filename_regex"
_DERIVED_SOURCE = "folder_name_recipe_derived"


@dataclass(frozen=True)
class RecipeDerivation:
    """A recipe's proposal for a sample id.

    ``verbatim`` holds fields lifted from a single capture group (source
    ``filename_regex``); ``derived`` holds fields a template synthesized from
    several captures (source ``folder_name_recipe_derived``). The two are
    disjoint by construction.

    ``validity_rules`` carries the rules the matched recipe declared, keyed by
    the field they gate: the repair supersedes a recorded value only where a
    rule for that field flags it. Carrying them here keeps the recipe and its
    rules together (one match yields both the proposal and the rules that
    govern it), so there is no second caller-supplied source of truth to fall
    out of step with the recipe.
    """

    recipe_id: str
    verbatim: Mapping[str, str] = field(default_factory=dict)
    derived: Mapping[str, str] = field(default_factory=dict)
    validity_rules: Mapping[str, tuple[ValidityRule, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class RepairedField:
    """A field the repair set or replaced, with its provenance."""

    field: str
    value: str
    source: str
    source_recipe_id: str
    kind: Literal["filled", "superseded"]


@dataclass(frozen=True)
class Supersession:
    """A recorded value the repair replaced, kept for the review log.

    ``recorded_value`` is the value that was on disk before the repair. It is
    retained here rather than dropped so the source is never silently lost, the
    supersession can be reviewed before a re-freeze, and the change is
    reversible.
    """

    field: str
    recorded_value: str
    superseded_to: str
    recipe_id: str
    rule: str


@dataclass(frozen=True)
class RepairResult:
    recipe_id: str | None
    repaired: tuple[RepairedField, ...]
    supersessions: tuple[Supersession, ...]

    @property
    def matched(self) -> bool:
        return self.recipe_id is not None


def _proposals(derivation: RecipeDerivation) -> dict[str, tuple[str, str]]:
    """Flatten a derivation to field -> (value, source).

    Verbatim captures win over a derived value for the same field; the two are
    disjoint in practice, and preferring the verbatim capture keeps the value
    attributed to the source that lifted it directly rather than synthesized it.
    """

    proposals: dict[str, tuple[str, str]] = {}
    for name, value in derivation.derived.items():
        proposals[name] = (value, _DERIVED_SOURCE)
    for name, value in derivation.verbatim.items():
        proposals[name] = (value, _VERBATIM_SOURCE)
    return proposals


def _is_present(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def repair_split_metadata(
    sample_id: str,
    recorded: Mapping[str, object],
    *,
    derive: Callable[[str], RecipeDerivation | None],
) -> RepairResult:
    """Fill absent fields (missing, ``None``, or blank) in ``recorded`` from
    ``derive(sample_id)`` and supersede present values only when a field's
    ``validity_rules`` flag them.

    Leaves unflagged recorded values untouched and logs every replacement in
    ``supersessions``.
    """

    derivation = derive(sample_id)
    if derivation is None:
        return RepairResult(recipe_id=None, repaired=(), supersessions=())

    rules = derivation.validity_rules or {}
    proposals = _proposals(derivation)

    repaired: list[RepairedField] = []
    supersessions: list[Supersession] = []

    for name, (value, source) in proposals.items():
        current = recorded.get(name)
        if not _is_present(current):
            repaired.append(
                RepairedField(
                    field=name,
                    value=value,
                    source=source,
                    source_recipe_id=derivation.recipe_id,
                    kind="filled",
                )
            )
            continue

        current_value = str(current)
        if current_value == value:
            continue

        fired = next(
            (
                rule
                for rule in rules.get(name, ())
                if rule.flags(current_value, sample_id)
            ),
            None,
        )
        if fired is None:
            continue

        repaired.append(
            RepairedField(
                field=name,
                value=value,
                source=source,
                source_recipe_id=derivation.recipe_id,
                kind="superseded",
            )
        )
        supersessions.append(
            Supersession(
                field=name,
                recorded_value=current_value,
                superseded_to=value,
                recipe_id=derivation.recipe_id,
                rule=fired.rule,
            )
        )

    return RepairResult(
        recipe_id=derivation.recipe_id,
        repaired=tuple(repaired),
        supersessions=tuple(supersessions),
    )


__all__ = [
    "ValidityRule",
    "RecipeDerivation",
    "RepairedField",
    "Supersession",
    "RepairResult",
    "repair_split_metadata",
]
