"""Adapt a sample-id recipe match into a split-metadata repair proposal.

:func:`derive_split_metadata` is the ``derive`` callable
:func:`ciliascope.finalization.split_metadata_repair.repair_split_metadata` expects: it
runs the sample-id recipes against a canonical sample id and returns the
matching recipe's :class:`RecipeDerivation`, or ``None`` when no recipe fires.
This is the seam between the regex/knowledge-pack layer and the repair core,
which stays free of both.
"""

from __future__ import annotations

from ciliascope.finalization.split_metadata_repair import RecipeDerivation
from ciliascope.io.source.cohort_patterns import CohortMatch, parse_sample_id


def recipe_derivation_from_match(match: CohortMatch) -> RecipeDerivation:
    """Convert a ``CohortMatch`` into a ``RecipeDerivation``, keeping verbatim
    ``fields`` separate from synthesized ``derived_fields`` and preserving
    ``validity_rules``.
    """
    return RecipeDerivation(
        recipe_id=match.pattern_name,
        verbatim=dict(match.fields),
        derived=dict(match.derived_fields),
        validity_rules={
            field_name: tuple(rules)
            for field_name, rules in match.validity_rules.items()
        },
    )


def derive_split_metadata(sample_id: str) -> RecipeDerivation | None:
    """Return the sample-id recipe proposal for ``sample_id``, or ``None``."""
    match = parse_sample_id(sample_id)
    if match is None:
        return None
    return recipe_derivation_from_match(match)


__all__ = ["recipe_derivation_from_match", "derive_split_metadata"]
