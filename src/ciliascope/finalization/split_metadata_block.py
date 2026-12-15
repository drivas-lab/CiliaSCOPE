"""Build a package's derived split-metadata block from a sample-id recipe.

The validity-gated repair in :mod:`ciliascope.finalization.split_metadata_repair`
proposes derived split-metadata values for a canonical sample id and logs any
supersession. This module turns that proposal into the package's
``derived_metadata`` block (one :class:`DerivedMetadataEntry` per repaired
field) and reads the fields the repair operates on off a
:class:`SamplePackage`, so finalization can attach the block without the repair
core depending on the package contract.

The recorded flat identity fields on the package are left untouched: a derived
value never overwrites the verbatim intake record, it rides in the separate
block, and the split reader prefers it there.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping

from ciliascope.contracts.sample_package import DerivedMetadataEntry, SamplePackage
from ciliascope.finalization.sample_id_derivation import derive_split_metadata
from ciliascope.finalization.split_metadata_repair import (
    RecipeDerivation,
    Supersession,
    repair_split_metadata,
)

# The split-metadata fields a sample-id recipe can supply. The repair only
# touches a field a recipe proposes, so listing the full derivable set here is
# safe: a recipe that names none of them leaves that field alone.
_DERIVABLE_SPLIT_METADATA_FIELDS: tuple[str, ...] = (
    "slide_id",
    "experiment_id",
    "position",
    "cell_line",
    "protocol",
    "replicate",
    "condition",
    "microscope",
    "objective",
    "acquisition_date",
)

DeriveCallable = Callable[[str], "RecipeDerivation | None"]


def build_derived_metadata_block(
    sample_id: str,
    recorded: Mapping[str, object],
    *,
    derive: DeriveCallable = derive_split_metadata,
) -> tuple[dict[str, DerivedMetadataEntry], tuple[Supersession, ...]]:
    """Run ``repair_split_metadata`` on ``sample_id`` and ``recorded`` (missing,
    ``None``, or blank means unset) and return ``(derived_metadata_block,
    supersessions)``.

    Superseded entries preserve the replaced recorded value and the rule that fired.
    """

    result = repair_split_metadata(sample_id, recorded, derive=derive)
    supersession_by_field = {item.field: item for item in result.supersessions}
    block: dict[str, DerivedMetadataEntry] = {}
    for repaired in result.repaired:
        if repaired.kind == "superseded":
            superseded = supersession_by_field[repaired.field]
            block[repaired.field] = DerivedMetadataEntry(
                value=repaired.value,
                source=repaired.source,
                source_recipe_id=repaired.source_recipe_id,
                kind="superseded",
                superseded_value=superseded.recorded_value,
                rule=superseded.rule,
            )
        else:
            block[repaired.field] = DerivedMetadataEntry(
                value=repaired.value,
                source=repaired.source,
                source_recipe_id=repaired.source_recipe_id,
                kind="filled",
            )
    return block, result.supersessions


def apply_split_metadata_repair(
    package: SamplePackage,
    *,
    derive: DeriveCallable = derive_split_metadata,
) -> tuple[SamplePackage, tuple[Supersession, ...]]:
    """Attach a derived_metadata block to ``package`` from its sample id.

    Reads the derivable split-metadata fields off the package, runs the repair,
    and returns a copy carrying the derived block together with the supersession
    log. When no recipe matches or the recipe proposes nothing new, the original
    package is returned unchanged with an empty log.
    """

    recorded = {
        name: getattr(package, name) for name in _DERIVABLE_SPLIT_METADATA_FIELDS
    }
    block, supersessions = build_derived_metadata_block(
        package.sample_id, recorded, derive=derive
    )
    if not block:
        return package, ()
    return dataclasses.replace(package, derived_metadata=block), supersessions


__all__ = [
    "build_derived_metadata_block",
    "apply_split_metadata_repair",
]
