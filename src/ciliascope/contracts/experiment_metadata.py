"""Canonical experiment metadata for image-folder workflows.

The record kept as ``experiment.yaml`` in an image folder: the experiment's
identity, its factor definitions, and per image the structure (replicate,
field), factor and acquisition values, each with its source. Only schema
version ``1.1`` is read; a record of any other version, or one naming a
source this version does not record, is refused with an instruction to set
it aside.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

from ciliascope.errors import InputRefusal

from .validators import optional_provenance_text, provenance_text, require_mapping
from .provenance import (
    METADATA_SOURCE_VALUES,
    METADATA_SOURCES_REQUIRING_RECIPE_ID,
    MetadataSource,
)

MetadataValueType = Literal["categorical", "ordered", "continuous"]
StructureMetadataKey = Literal["replicate", "field"]

_VALUE_TYPES = frozenset({"categorical", "ordered", "continuous"})
_SOURCES = frozenset(METADATA_SOURCE_VALUES)
_STRUCTURE_KEYS = frozenset({"replicate", "field"})
_SCHEMA_VERSION = "1.1"


EXPERIMENT_RECORD_NOT_READ = (
    "this version of CiliaSCOPE did not write it and does not read it. Move "
    "experiment.yaml out of the folder; CiliaSCOPE writes a new one the next time the "
    "folder is opened or run, and the conditions have to be entered again."
)
"""What a person is told to do with an experiment record this version does not read.

A record stating no version or one this reader does not know, or naming a
value source it does not record, was written by another program or
version; it is set aside and rebuilt rather than corrected by hand.
"""


def _unread_schema_version_sentence(stated: object) -> str:
    """What a person is told of an experiment record whose version this reader does not read.

    It says what the record states and what to do with the record.
    """

    if stated is None:
        return f"This experiment record states no version; {EXPERIMENT_RECORD_NOT_READ}"
    if isinstance(stated, str):
        return f'This experiment record states version "{stated}"; {EXPERIMENT_RECORD_NOT_READ}'
    return (
        f"This experiment record states its version as the number {stated}; "
        f"{EXPERIMENT_RECORD_NOT_READ}"
    )


def _require_sequence(value: object, field_name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InputRefusal(f"{field_name} must be a sequence")
    return value


@dataclass(frozen=True)
class MetadataValue:
    """One metadata value and where it came from.

    Attributes
    ----------
    value : str
        The value; real text, never a placeholder.
    source : MetadataSource
        Where the value came from; the vocabulary and its meanings are in
        :mod:`ciliascope.contracts.provenance`.
    source_recipe_id : str | None
        The recipe that produced the value. Required for the sources that
        exist nowhere verbatim on disk
        (:data:`~ciliascope.contracts.provenance.METADATA_SOURCES_REQUIRING_RECIPE_ID`).
    """

    value: str
    source: MetadataSource
    source_recipe_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", provenance_text(self.value, "value"))
        if self.source not in _SOURCES:
            raise InputRefusal(f"source must be one of {sorted(_SOURCES)}, got {self.source!r}")
        object.__setattr__(
            self,
            "source_recipe_id",
            optional_provenance_text(self.source_recipe_id, "source_recipe_id"),
        )
        if self.source in METADATA_SOURCES_REQUIRING_RECIPE_ID and self.source_recipe_id is None:
            raise InputRefusal(
                f"source {self.source!r} requires source_recipe_id: the value exists "
                "nowhere verbatim on disk, so the recipe that produced it must be named"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "source": self.source,
            "source_recipe_id": self.source_recipe_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MetadataValue:
        """Read one value of an experiment record.

        A source this version does not record is refused as a record this
        version did not write, with what to do with it.
        """
        mapping = require_mapping(payload, "metadata value")
        source = mapping.get("source")
        if source not in _SOURCES:
            raise InputRefusal(
                f"This experiment record says a value came from {source!r}, which this "
                f"version of CiliaSCOPE does not record; {EXPERIMENT_RECORD_NOT_READ}"
            )
        return cls(
            value=cast(str, mapping.get("value")),
            source=cast(MetadataSource, mapping.get("source")),
            source_recipe_id=cast(str | None, mapping.get("source_recipe_id")),
        )


@dataclass(frozen=True)
class FactorDefinition:
    """One experimental factor the images vary over.

    Attributes
    ----------
    key : str
        The factor's key, which image factor values are filed under.
    label : str
        The name shown for the factor.
    value_type : MetadataValueType
        ``categorical``, ``ordered`` or ``continuous``.
    unit : str | None
        The unit of the factor's values, when they have one.
    ordered_values : tuple[str, ...]
        The levels in order, unique. Required for an ``ordered`` factor and
        refused for the other types.
    """

    key: str
    label: str
    value_type: MetadataValueType
    unit: str | None = None
    ordered_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", provenance_text(self.key, "factor key"))
        object.__setattr__(self, "label", provenance_text(self.label, "factor label"))
        if self.value_type not in _VALUE_TYPES:
            raise InputRefusal(
                f"value_type must be one of {sorted(_VALUE_TYPES)}, got {self.value_type!r}"
            )
        object.__setattr__(self, "unit", optional_provenance_text(self.unit, "factor unit"))
        ordered_values = tuple(
            provenance_text(value, "ordered value") for value in self.ordered_values
        )
        if len(set(ordered_values)) != len(ordered_values):
            raise InputRefusal("ordered_values must be unique")
        if self.value_type == "ordered" and not ordered_values:
            raise InputRefusal("ordered factors require ordered_values")
        if self.value_type != "ordered" and ordered_values:
            raise InputRefusal("ordered_values are only valid for ordered factors")
        object.__setattr__(self, "ordered_values", ordered_values)

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "value_type": self.value_type,
            "unit": self.unit,
            "ordered_values": list(self.ordered_values),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> FactorDefinition:
        mapping = require_mapping(payload, "factor definition")
        raw_ordered = mapping.get("ordered_values", ())
        return cls(
            key=cast(str, mapping.get("key")),
            label=cast(str, mapping.get("label")),
            value_type=cast(MetadataValueType, mapping.get("value_type")),
            unit=cast(str | None, mapping.get("unit")),
            ordered_values=tuple(
                cast(str, item) for item in _require_sequence(raw_ordered, "ordered_values")
            ),
        )


def _metadata_value_mapping(payload: object, field_name: str) -> Mapping[str, MetadataValue]:
    mapping = require_mapping(payload, field_name)
    normalized: dict[str, MetadataValue] = {}
    for raw_key, raw_value in mapping.items():
        key = provenance_text(raw_key, f"{field_name} key")
        if key in normalized:
            raise InputRefusal(f"duplicate {field_name} key: {key!r}")
        normalized[key] = MetadataValue.from_dict(require_mapping(raw_value, f"{field_name}.{key}"))
    return MappingProxyType(normalized)


@dataclass(frozen=True)
class ClearedMetadata:
    """Metadata values a person deliberately cleared.

    A value named here stays absent from the metadata fields. The record says
    only that the absence was deliberate, so reopening the folder does not
    mistake it for a value never filled in and infer it from the filename
    again.

    Attributes
    ----------
    structure : tuple[StructureMetadataKey, ...]
        Cleared structure keys (``replicate``, ``field``), unique, held
        sorted.
    factors : tuple[str, ...]
        Cleared factor keys, unique, held sorted.
    """

    structure: tuple[StructureMetadataKey, ...] = ()
    factors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        structure = tuple(self.structure)
        duplicate_structure = _first_duplicate(structure)
        if duplicate_structure is not None:
            raise InputRefusal(f"duplicate cleared structure key: {duplicate_structure!r}")
        for key in structure:
            if key not in _STRUCTURE_KEYS:
                raise InputRefusal(
                    f"cleared structure key must be one of {sorted(_STRUCTURE_KEYS)}, got {key!r}"
                )
        factors = tuple(provenance_text(key, "cleared factor key") for key in self.factors)
        duplicate_factor = _first_duplicate(factors)
        if duplicate_factor is not None:
            raise InputRefusal(f"duplicate cleared factor key: {duplicate_factor!r}")
        object.__setattr__(self, "structure", tuple(sorted(structure)))
        object.__setattr__(self, "factors", tuple(sorted(factors)))

    def to_dict(self) -> dict[str, object]:
        return {
            "structure": list(self.structure),
            "factors": list(self.factors),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ClearedMetadata:
        mapping = require_mapping(payload, "cleared metadata")
        raw_structure = _require_sequence(mapping.get("structure", ()), "cleared.structure")
        raw_factors = _require_sequence(mapping.get("factors", ()), "cleared.factors")
        return cls(
            structure=tuple(cast(StructureMetadataKey, item) for item in raw_structure),
            factors=tuple(cast(str, item) for item in raw_factors),
        )


@dataclass(frozen=True)
class ImageMetadata:
    """The metadata of one image of the experiment.

    Attributes
    ----------
    sample_id : str
        The image's sample id.
    replicate, field : MetadataValue | None
        The image's replicate and field, or ``None`` when not known. A value
        cannot be both present and cleared.
    factors : Mapping[str, MetadataValue]
        Factor values by factor key; every key must have a
        :class:`FactorDefinition` in the experiment.
    acquisition : Mapping[str, MetadataValue]
        Acquisition values by key.
    cleared : ClearedMetadata
        Values deliberately cleared for this image.
    """

    sample_id: str
    replicate: MetadataValue | None
    field: MetadataValue | None
    factors: Mapping[str, MetadataValue]
    acquisition: Mapping[str, MetadataValue]
    cleared: ClearedMetadata = field(default_factory=ClearedMetadata)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", provenance_text(self.sample_id, "sample_id"))
        object.__setattr__(self, "factors", MappingProxyType(dict(self.factors)))
        object.__setattr__(self, "acquisition", MappingProxyType(dict(self.acquisition)))
        if not isinstance(self.cleared, ClearedMetadata):
            raise TypeError("cleared must be ClearedMetadata")
        for name, values in (("factor", self.factors), ("acquisition", self.acquisition)):
            for key, value in values.items():
                provenance_text(key, f"{name} key")
                if not isinstance(value, MetadataValue):
                    raise TypeError(f"{name} value for {key!r} must be MetadataValue")
        for name, value in (("replicate", self.replicate), ("field", self.field)):
            if value is not None and not isinstance(value, MetadataValue):
                raise TypeError(f"{name} must be MetadataValue or None")
            if value is not None and name in self.cleared.structure:
                raise InputRefusal(f"{name} cannot be both present and cleared")
        contradictory_factors = sorted(set(self.factors) & set(self.cleared.factors))
        if contradictory_factors:
            raise InputRefusal(
                "factor metadata cannot be both present and cleared: "
                + ", ".join(contradictory_factors)
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "replicate": None if self.replicate is None else self.replicate.to_dict(),
            "field": None if self.field is None else self.field.to_dict(),
            "factors": {key: value.to_dict() for key, value in self.factors.items()},
            "acquisition": {key: value.to_dict() for key, value in self.acquisition.items()},
            "cleared": self.cleared.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ImageMetadata:
        mapping = require_mapping(payload, "image metadata")

        def optional_value(name: str) -> MetadataValue | None:
            raw = mapping.get(name)
            if raw is None:
                return None
            return MetadataValue.from_dict(require_mapping(raw, name))

        return cls(
            sample_id=cast(str, mapping.get("sample_id")),
            replicate=optional_value("replicate"),
            field=optional_value("field"),
            factors=_metadata_value_mapping(mapping.get("factors", {}), "factors"),
            acquisition=_metadata_value_mapping(mapping.get("acquisition", {}), "acquisition"),
            cleared=ClearedMetadata.from_dict(
                require_mapping(mapping.get("cleared", {}), "cleared")
            ),
        )


@dataclass(frozen=True)
class ExperimentMetadata:
    """The experiment record of one image folder.

    Attributes
    ----------
    experiment_id : str
        The experiment's identity.
    label : str
        The experiment's name as shown.
    factors : tuple[FactorDefinition, ...]
        The factor definitions, unique by key.
    images : tuple[ImageMetadata, ...]
        One entry per image, unique by sample id.
    schema_version : str
        The record's schema version, always ``1.1``; the only version
        :meth:`from_dict` reads.
    """

    experiment_id: str
    label: str
    factors: tuple[FactorDefinition, ...]
    images: tuple[ImageMetadata, ...]
    schema_version: str = field(init=False, default=_SCHEMA_VERSION)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "experiment_id",
            provenance_text(self.experiment_id, "experiment_id"),
        )
        object.__setattr__(self, "label", provenance_text(self.label, "label"))
        object.__setattr__(self, "factors", tuple(self.factors))
        object.__setattr__(self, "images", tuple(self.images))
        factor_keys = [factor.key for factor in self.factors]
        duplicate_factor = _first_duplicate(factor_keys)
        if duplicate_factor is not None:
            raise InputRefusal(f"duplicate factor key: {duplicate_factor!r}")
        sample_ids = [image.sample_id for image in self.images]
        duplicate_sample = _first_duplicate(sample_ids)
        if duplicate_sample is not None:
            raise InputRefusal(f"duplicate sample_id: {duplicate_sample!r}")
        defined = set(factor_keys)
        for image in self.images:
            for key in image.factors:
                if key not in defined:
                    raise InputRefusal(
                        f"image {image.sample_id!r} factor {key!r} has no factor definition"
                    )
            for key in image.cleared.factors:
                if key not in defined:
                    raise InputRefusal(
                        f"image {image.sample_id!r} cleared factor {key!r} has no factor definition"
                    )

    def image(self, sample_id: str) -> ImageMetadata:
        for image in self.images:
            if image.sample_id == sample_id:
                return image
        raise KeyError(sample_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "label": self.label,
            "factors": [factor.to_dict() for factor in self.factors],
            "images": [image.to_dict() for image in self.images],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ExperimentMetadata:
        mapping = require_mapping(payload, "experiment metadata")
        schema_version = mapping.get("schema_version")
        if schema_version != _SCHEMA_VERSION:
            raise InputRefusal(_unread_schema_version_sentence(schema_version))
        raw_factors = _require_sequence(mapping.get("factors"), "factors")
        raw_images = _require_sequence(mapping.get("images"), "images")
        return cls(
            experiment_id=cast(str, mapping.get("experiment_id")),
            label=cast(str, mapping.get("label")),
            factors=tuple(
                FactorDefinition.from_dict(require_mapping(item, "factor")) for item in raw_factors
            ),
            images=tuple(
                ImageMetadata.from_dict(require_mapping(item, "image")) for item in raw_images
            ),
        )


def _first_duplicate(values: Sequence[str]) -> str | None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            return value
        seen.add(value)
    return None
