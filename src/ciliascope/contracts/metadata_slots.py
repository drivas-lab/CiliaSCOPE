"""Structured value/source slots for sample-package metadata.

A :class:`MetadataSlot` pairs one metadata value with the source that
attests it. :func:`cohort_metadata_slots` builds the cohort block
(condition, replicate, position, objective, acquisition date, glucose,
insulin) of those slots from free-text values, refusing any value whose
source is outside the metadata-source vocabulary written to sample.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ciliascope.contracts.provenance import (
    METADATA_SOURCE_VALUES,
    METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID,
)

MISSING_METADATA_VALUE: Final = object()


@dataclass(frozen=True)
class MetadataSlot:
    """One metadata field plus its source and optional source recipe."""

    value: object = MISSING_METADATA_VALUE
    source: str | None = None
    source_recipe_id: str | None = None

    @property
    def has_value(self) -> bool:
        return self.value is not MISSING_METADATA_VALUE

    def as_kwargs(self, field_name: str) -> dict[str, object]:
        kwargs: dict[str, object] = {}
        if self.has_value:
            kwargs[field_name] = self.value
        kwargs[f"{field_name}_source"] = self.source
        if self.source_recipe_id is not None:
            kwargs[f"{field_name}_source_recipe_id"] = self.source_recipe_id
        return kwargs


@dataclass(frozen=True)
class CohortFields:
    """The seven cohort-metadata values of one sample, each with its source.

    Every value is the text as entered or inferred, before numeric
    conversion. Each ``*_source`` is a metadata-source value
    (``"folder_name"``, ``"ome_xml"``, ``"sidecar"``, ``"user_supplied"``,
    ...) or ``""`` when the field has no value. Recipe-id fields name the
    folder or filename regex that produced a value when one exists.
    """

    condition: str = ""
    condition_source: str = ""
    condition_source_recipe_id: str | None = None
    replicate: str = ""
    replicate_source: str = ""
    replicate_source_recipe_id: str | None = None
    position: str = ""
    position_source: str = ""
    position_source_recipe_id: str | None = None
    objective: str = ""
    objective_source: str = ""
    objective_source_recipe_id: str | None = None
    acquisition_date: str = ""
    acquisition_date_source: str = ""
    acquisition_date_source_recipe_id: str | None = None
    glucose_mM: str = ""
    glucose_mM_source: str = ""
    glucose_mM_source_recipe_id: str | None = None
    insulin_nM: str = ""
    insulin_nM_source: str = ""
    insulin_nM_source_recipe_id: str | None = None


# The canonical cohort-metadata sources are exactly the contract's
# metadata-source vocabulary; deriving the set from the single contract
# tuple keeps it from drifting out of sync with the top-level metadata
# source set and with the wire vocabulary on disk.
_CANONICAL_COHORT_SOURCES: frozenset[str] = frozenset(METADATA_SOURCE_VALUES)


def cohort_metadata_slots(fields: CohortFields) -> dict[str, MetadataSlot]:
    """Translate cohort field values into structured metadata slots.

    Each populated field is paired with its source. Numeric fields
    (``glucose_mM``, ``insulin_nM``) are coerced to ``float``. A
    populated value with an unrecognized source, or a nonnumeric value
    in a numeric field, is rejected instead of disappearing from the
    manifest.
    """

    def _string_pair(text: str, source: str) -> tuple[str | None, str | None]:
        stripped = text.strip()
        if not stripped:
            return None, None
        if source not in _CANONICAL_COHORT_SOURCES:
            raise ValueError(
                f"folder metadata value {stripped!r} has non-canonical "
                f"source {source!r}"
            )
        return stripped, source

    def _float_pair(text: str, source: str) -> tuple[float | None, str | None]:
        value, src = _string_pair(text, source)
        if value is None:
            return None, None
        try:
            return float(value), src
        except ValueError:
            raise ValueError(
                f"folder metadata value {value!r} is not a valid number"
            ) from None

    def _recipe_id_for(
        source: str | None,
        recipe_id: str | None,
    ) -> str | None:
        if source in METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID:
            normalized = (recipe_id or "").strip()
            return normalized or None
        return None

    condition, condition_source = _string_pair(
        fields.condition, fields.condition_source
    )
    replicate, replicate_source = _string_pair(
        fields.replicate, fields.replicate_source
    )
    position, position_source = _string_pair(
        fields.position, fields.position_source
    )
    objective, objective_source = _string_pair(
        fields.objective, fields.objective_source
    )
    acquisition_date, acquisition_date_source = _string_pair(
        fields.acquisition_date, fields.acquisition_date_source
    )
    glucose_value, glucose_source = _float_pair(
        fields.glucose_mM, fields.glucose_mM_source
    )
    insulin_value, insulin_source = _float_pair(
        fields.insulin_nM, fields.insulin_nM_source
    )
    return {
        "condition": MetadataSlot(
            condition,
            condition_source,
            _recipe_id_for(condition_source, fields.condition_source_recipe_id),
        ),
        "replicate": MetadataSlot(
            replicate,
            replicate_source,
            _recipe_id_for(replicate_source, fields.replicate_source_recipe_id),
        ),
        "position": MetadataSlot(
            position,
            position_source,
            _recipe_id_for(position_source, fields.position_source_recipe_id),
        ),
        "objective": MetadataSlot(
            objective,
            objective_source,
            _recipe_id_for(objective_source, fields.objective_source_recipe_id),
        ),
        "acquisition_date": MetadataSlot(
            acquisition_date,
            acquisition_date_source,
            _recipe_id_for(
                acquisition_date_source,
                fields.acquisition_date_source_recipe_id,
            ),
        ),
        "glucose_mM": MetadataSlot(
            glucose_value,
            glucose_source,
            _recipe_id_for(glucose_source, fields.glucose_mM_source_recipe_id),
        ),
        "insulin_nM": MetadataSlot(
            insulin_value,
            insulin_source,
            _recipe_id_for(insulin_source, fields.insulin_nM_source_recipe_id),
        ),
    }


__all__ = (
    "MISSING_METADATA_VALUE",
    "CohortFields",
    "MetadataSlot",
    "cohort_metadata_slots",
)
