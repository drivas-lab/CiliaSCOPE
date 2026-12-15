"""Prefill suggestions derived from explicit experiment metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from ciliascope.contracts.experiment_metadata import FactorDefinition
from ciliascope.contracts.provenance import METADATA_SOURCE_VALUES

from .project import ImageKey
from .run_folder import RunFolder

_INFERRED_FROM_A_NAME_PATTERN: frozenset[str] = frozenset(
    {"filename_regex", "folder_name", "folder_name_recipe_derived"}
)
_ACCEPTED_SOURCES: frozenset[str] = (
    frozenset(METADATA_SOURCE_VALUES) - _INFERRED_FROM_A_NAME_PATTERN - {"legacy_unattested"}
)
"""Sources a prefill suggestion is willing to carry forward.

A suggestion proposes a value the scientist has not yet confirmed, so it may
only rest on a value someone or something asserted: typed in the form, written
in a sidecar, read from the file's own acquisition metadata. A value inferred
from a folder or filename pattern is a guess about a naming convention, and
offering it as a suggestion would launder that guess into the record.
``legacy_unattested`` marks a value whose origin was never recorded, which is
no basis for a suggestion either."""


@dataclass(frozen=True)
class FactorSuggestion:
    """Suggested values of one experiment factor.

    Attributes
    ----------
    key : str
        The factor's key.
    label : str
        The factor's label, from its definition.
    values : Mapping[ImageKey, str]
        The suggested value by ``(run_id, sample_id)``; stored as a
        read-only copy.
    """

    key: str
    label: str
    values: Mapping[ImageKey, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class PrefillSuggestions:
    """Replicate and factor values a comparison may offer before anyone confirms them.

    Attributes
    ----------
    replicate : Mapping[ImageKey, str]
        Suggested Replicate by ``(run_id, sample_id)``; stored as a
        read-only copy.
    factors : tuple of FactorSuggestion
        One entry per factor the runs define, except a factor two runs
        define differently.
    """

    replicate: Mapping[ImageKey, str]
    factors: tuple[FactorSuggestion, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "replicate", MappingProxyType(dict(self.replicate)))


def _signature(definition: FactorDefinition) -> tuple[object, ...]:
    return definition.value_type, definition.unit, definition.ordered_values


def prefill_suggestions(runs: Sequence[RunFolder]) -> PrefillSuggestions:
    """Collect suggestions from the runs' experiment metadata.

    Parameters
    ----------
    runs : Sequence[RunFolder]
        Runs to read; a run without ``experiment.yaml`` contributes nothing.

    Returns
    -------
    PrefillSuggestions
        Only values whose recorded source is in ``_ACCEPTED_SOURCES`` are
        kept. A factor whose value type, unit or ordered values differ
        between runs is left out entirely; its first definition's label is
        used otherwise.
    """
    replicate: dict[ImageKey, str] = {}
    definitions: dict[str, FactorDefinition] = {}
    conflicts: set[str] = set()
    for run in runs:
        if run.experiment is None:
            continue
        for definition in run.experiment.factors:
            previous = definitions.setdefault(definition.key, definition)
            if _signature(previous) != _signature(definition):
                conflicts.add(definition.key)
        for image in run.experiment.images:
            if image.replicate is not None and image.replicate.source in _ACCEPTED_SOURCES:
                replicate[(run.run_id, image.sample_id)] = image.replicate.value
    values: dict[str, dict[ImageKey, str]] = {
        key: {} for key in definitions if key not in conflicts
    }
    for run in runs:
        if run.experiment is None:
            continue
        for image in run.experiment.images:
            for key, value in image.factors.items():
                if key in values and value.source in _ACCEPTED_SOURCES:
                    values[key][(run.run_id, image.sample_id)] = value.value
    return PrefillSuggestions(
        replicate,
        tuple(
            FactorSuggestion(key, definition.label, values[key])
            for key, definition in definitions.items()
            if key not in conflicts
        ),
    )
