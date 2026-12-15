"""Atomic persistence for canonical image-folder experiment metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.experiment_metadata import (
    ExperimentMetadata,
    FactorDefinition,
    ImageMetadata,
    MetadataSource,
    MetadataValue,
)


def _may_fill(current: MetadataValue | None) -> bool:
    return current is None


def _without(values: Sequence[str], removed: str) -> tuple[str, ...]:
    return tuple(value for value in values if value != removed)


def _with(values: Sequence[str], added: str) -> tuple[str, ...]:
    return tuple(sorted(set(values) | {added}))


@dataclass(frozen=True)
class InferredImageMetadata:
    """Candidate metadata for one image, applied only to blank fields.

    Explicitly cleared ``replicate``, ``field`` and factor keys stay blank during
    inference, whereas removed acquisition keys may be inferred again.
    """

    sample_id: str
    replicate: MetadataValue | None = None
    field: MetadataValue | None = None
    factors: Mapping[str, MetadataValue] = dataclass_field(default_factory=dict)
    acquisition: Mapping[str, MetadataValue] = dataclass_field(default_factory=dict)


class ExperimentMetadataStore:
    """Read and atomically update one ``experiment.yaml`` manifest."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.path = self.root / "experiment.yaml"

    def read(self) -> ExperimentMetadata:
        """Read and validate ``experiment.yaml`` from this store."""
        return ExperimentMetadata.from_dict(read_yaml(self.path))

    def write_snapshot(self, manifest: ExperimentMetadata) -> ExperimentMetadata:
        """Atomically overwrite ``experiment.yaml`` with ``manifest`` without merging
        existing values.

        Raises ``TypeError`` if ``manifest`` is not an ``ExperimentMetadata``
        instance.
        """

        if not isinstance(manifest, ExperimentMetadata):
            raise TypeError("manifest must be an ExperimentMetadata value")
        return self._write(manifest)

    def initialize(
        self,
        *,
        experiment_id: str,
        label: str,
        sample_ids: Sequence[str],
        inferences: Sequence[InferredImageMetadata] = (),
    ) -> ExperimentMetadata:
        """Create ``experiment.yaml`` or extend its roster and fill blank fields from
        ``inferences`` in at most one write.

        Retains any existing ``experiment_id``, ``label`` and populated values, and
        skips writing when nothing changes.
        """

        self.root.mkdir(parents=True, exist_ok=True)
        existing = self.read() if self.path.exists() else None
        if existing is None:
            manifest = ExperimentMetadata(
                experiment_id=experiment_id,
                label=label,
                factors=(),
                images=tuple(_empty_image(sample_id) for sample_id in sample_ids),
            )
        else:
            manifest = _with_roster(existing, sample_ids)
        for inferred in inferences:
            manifest = _with_inference(manifest, inferred)
        if manifest == existing:
            return manifest
        return self._write(manifest)

    def merge_roster(self, sample_ids: Sequence[str]) -> ExperimentMetadata:
        """Append any missing ``sample_ids`` with empty metadata, skipping the write
        when the roster is unchanged.
        """
        manifest = self.read()
        extended = _with_roster(manifest, sample_ids)
        if extended == manifest:
            return manifest
        return self._write(extended)

    def merge_inference(
        self,
        sample_id: str,
        *,
        replicate: MetadataValue | None = None,
        field: MetadataValue | None = None,
        factors: Mapping[str, MetadataValue] | None = None,
        acquisition: Mapping[str, MetadataValue] | None = None,
    ) -> ExperimentMetadata:
        """Fill blank metadata fields for ``sample_id`` and write ``experiment.yaml``.

        Respects explicit clear flags on ``replicate``, ``field`` and factors (not
        acquisition), and defines any unknown factor as categorical.
        """

        return self._write(
            _with_inference(
                self.read(),
                InferredImageMetadata(
                    sample_id,
                    replicate=replicate,
                    field=field,
                    factors=dict(factors or {}),
                    acquisition=dict(acquisition or {}),
                ),
            )
        )

    def set_label(self, label: str) -> ExperimentMetadata:
        """Replace the experiment display label and write ``experiment.yaml``."""
        return self._write(replace(self.read(), label=label))

    def set_structure(
        self,
        sample_id: str,
        *,
        replicate: str | None = None,
        field: str | None = None,
    ) -> ExperimentMetadata:
        """Record user-supplied ``replicate`` and/or ``field`` for ``sample_id`` and
        lift their clear flags.

        Passing ``None`` leaves the stored value and clear flag untouched.
        """
        manifest = self.read()
        image = manifest.image(sample_id)
        cleared_structure = image.cleared.structure
        if replicate is not None:
            cleared_structure = _without(cleared_structure, "replicate")
        if field is not None:
            cleared_structure = _without(cleared_structure, "field")
        updated = replace(
            image,
            replicate=(
                image.replicate if replicate is None else MetadataValue(replicate, "user_supplied")
            ),
            field=(image.field if field is None else MetadataValue(field, "user_supplied")),
            cleared=replace(image.cleared, structure=cleared_structure),
        )
        return self._write(_replace_image(manifest, updated))

    def define_factor(self, definition: FactorDefinition) -> ExperimentMetadata:
        """Add or replace a factor definition after validating all existing image values
        for that key.

        Raises ``ValueError`` if any stored value is outside ``ordered_values`` or is
        not a finite number for a continuous factor.
        """
        manifest = self.read()
        for image in manifest.images:
            current = image.factors.get(definition.key)
            if current is not None:
                _validate_factor_value(definition, current.value)
        factors = tuple(
            definition if factor.key == definition.key else factor for factor in manifest.factors
        )
        if all(factor.key != definition.key for factor in manifest.factors):
            factors += (definition,)
        return self._write(replace(manifest, factors=factors))

    def define_factor_value(
        self,
        sample_id: str,
        definition: FactorDefinition,
        value: str,
    ) -> ExperimentMetadata:
        """Save a factor definition and set ``sample_id``'s user-supplied value together
        in one write, lifting any clear flag on that factor.

        Raises ``ValueError`` if ``value`` or any other image's retained value is
        incompatible with ``definition``.
        """

        manifest = self.read()
        _validate_factor_value(definition, value)
        factors = tuple(
            definition if factor.key == definition.key else factor for factor in manifest.factors
        )
        if all(factor.key != definition.key for factor in manifest.factors):
            factors += (definition,)
        image = manifest.image(sample_id)
        images = []
        for candidate in manifest.images:
            candidate_value = (
                value
                if candidate.sample_id == sample_id
                else (
                    None
                    if candidate.factors.get(definition.key) is None
                    else candidate.factors[definition.key].value
                )
            )
            if candidate_value is not None:
                _validate_factor_value(definition, candidate_value)
            if candidate.sample_id != sample_id:
                images.append(candidate)
                continue
            image_factors = dict(image.factors)
            image_factors[definition.key] = MetadataValue(value, "user_supplied")
            images.append(
                replace(
                    image,
                    factors=image_factors,
                    cleared=replace(
                        image.cleared,
                        factors=_without(image.cleared.factors, definition.key),
                    ),
                )
            )
        return self._write(replace(manifest, factors=factors, images=tuple(images)))

    def remove_factor(self, factor_key: str) -> ExperimentMetadata:
        """Remove ``factor_key``, all its per-image values and its clear flags, raising
        ``ValueError`` if it is not defined.
        """
        manifest = self.read()
        if all(factor.key != factor_key for factor in manifest.factors):
            raise ValueError(f"factor is not defined: {factor_key!r}")
        factors = tuple(factor for factor in manifest.factors if factor.key != factor_key)
        images = tuple(
            replace(
                image,
                factors={key: value for key, value in image.factors.items() if key != factor_key},
                cleared=replace(
                    image.cleared,
                    factors=_without(image.cleared.factors, factor_key),
                ),
            )
            for image in manifest.images
        )
        return self._write(replace(manifest, factors=factors, images=images))

    def set_factor_value(
        self,
        sample_id: str,
        factor_key: str,
        value: str,
        *,
        source: MetadataSource,
        source_recipe_id: str | None = None,
    ) -> ExperimentMetadata:
        """Record a factor value with provenance for ``sample_id`` and lift any clear
        flag on ``factor_key``.

        Defines an unknown factor as categorical and raises ``ValueError`` if
        ``value`` violates the factor definition.
        """
        manifest = _ensure_factor_definitions(
            self.read(), {factor_key: MetadataValue(value, source, source_recipe_id)}
        )
        definition = next(factor for factor in manifest.factors if factor.key == factor_key)
        _validate_factor_value(definition, value)
        image = manifest.image(sample_id)
        factors = dict(image.factors)
        factors[factor_key] = MetadataValue(value, source, source_recipe_id)
        cleared = replace(
            image.cleared,
            factors=_without(image.cleared.factors, factor_key),
        )
        return self._write(
            _replace_image(manifest, replace(image, factors=factors, cleared=cleared))
        )

    def set_acquisition_value(
        self,
        sample_id: str,
        key: str,
        value: str,
        *,
        source: MetadataSource,
        source_recipe_id: str | None = None,
    ) -> ExperimentMetadata:
        """Record an acquisition metadata value with provenance for ``sample_id`` and
        write ``experiment.yaml``.
        """
        manifest = self.read()
        image = manifest.image(sample_id)
        acquisition = dict(image.acquisition)
        acquisition[key] = MetadataValue(value, source, source_recipe_id)
        return self._write(_replace_image(manifest, replace(image, acquisition=acquisition)))

    def clear_factor_value(self, sample_id: str, factor_key: str) -> ExperimentMetadata:
        """Remove ``factor_key`` from ``sample_id`` and mark it cleared so future
        inference will not refill it.
        """
        manifest = self.read()
        image = manifest.image(sample_id)
        factors = dict(image.factors)
        factors.pop(factor_key, None)
        cleared = replace(
            image.cleared,
            factors=_with(image.cleared.factors, factor_key),
        )
        return self._write(
            _replace_image(manifest, replace(image, factors=factors, cleared=cleared))
        )

    def clear_structure(self, sample_id: str, key: str) -> ExperimentMetadata:
        """Clear ``replicate`` or ``field`` on ``sample_id`` and mark it cleared so
        future inference will not refill it.

        Raises ``ValueError`` for any other key.
        """
        if key not in {"replicate", "field"}:
            raise ValueError("structure key must be 'replicate' or 'field'")
        manifest = self.read()
        image = manifest.image(sample_id)
        cleared = replace(
            image.cleared,
            structure=_with(image.cleared.structure, key),
        )
        return self._write(_replace_image(manifest, replace(image, **{key: None}, cleared=cleared)))

    def clear_acquisition_value(self, sample_id: str, key: str) -> ExperimentMetadata:
        """Remove an acquisition metadata key from ``sample_id`` without blocking future
        inference from refilling it.
        """
        manifest = self.read()
        image = manifest.image(sample_id)
        acquisition = dict(image.acquisition)
        acquisition.pop(key, None)
        return self._write(_replace_image(manifest, replace(image, acquisition=acquisition)))

    def _write(self, manifest: ExperimentMetadata) -> ExperimentMetadata:
        self.root.mkdir(parents=True, exist_ok=True)
        write_yaml(self.path, manifest.to_dict())
        return manifest


def _empty_image(sample_id: str) -> ImageMetadata:
    return ImageMetadata(sample_id, None, None, {}, {})


def _with_roster(manifest: ExperimentMetadata, sample_ids: Sequence[str]) -> ExperimentMetadata:
    """``manifest`` listing every one of ``sample_ids``, new ones appended empty."""

    known = {image.sample_id for image in manifest.images}
    additions = tuple(
        _empty_image(sample_id) for sample_id in sample_ids if sample_id not in known
    )
    if not additions:
        return manifest
    return replace(manifest, images=manifest.images + additions)


def _with_inference(
    manifest: ExperimentMetadata, inferred: InferredImageMetadata
) -> ExperimentMetadata:
    """Return ``manifest`` with ``inferred`` filling blank fields for its image,
    defining unknown factors as categorical and respecting explicit clear flags on
    ``replicate``, ``field`` and factors.
    """

    factor_values = dict(inferred.factors)
    manifest = _ensure_factor_definitions(manifest, factor_values)
    image = manifest.image(inferred.sample_id)
    merged_factors = dict(image.factors)
    for key, value in factor_values.items():
        if key not in image.cleared.factors and _may_fill(merged_factors.get(key)):
            merged_factors[key] = value
    merged_acquisition = dict(image.acquisition)
    for key, value in inferred.acquisition.items():
        if _may_fill(merged_acquisition.get(key)):
            merged_acquisition[key] = value
    updated = replace(
        image,
        replicate=(
            inferred.replicate
            if "replicate" not in image.cleared.structure and _may_fill(image.replicate)
            else image.replicate
        ),
        field=(
            inferred.field
            if "field" not in image.cleared.structure and _may_fill(image.field)
            else image.field
        ),
        factors=merged_factors,
        acquisition=merged_acquisition,
    )
    return _replace_image(manifest, updated)


def _replace_image(manifest: ExperimentMetadata, updated: ImageMetadata) -> ExperimentMetadata:
    images = tuple(
        updated if image.sample_id == updated.sample_id else image for image in manifest.images
    )
    return replace(manifest, images=images)


def _ensure_factor_definitions(
    manifest: ExperimentMetadata, factors: Mapping[str, MetadataValue]
) -> ExperimentMetadata:
    defined = {factor.key for factor in manifest.factors}
    additions = tuple(
        FactorDefinition(key, key.replace("_", " ").title(), "categorical")
        for key in factors
        if key not in defined
    )
    if not additions:
        return manifest
    return replace(manifest, factors=manifest.factors + additions)


def _validate_factor_value(definition: FactorDefinition, value: str) -> None:
    MetadataValue(value, "user_supplied")
    if definition.value_type == "ordered" and value not in definition.ordered_values:
        raise ValueError(
            f"factor {definition.key!r} value must be one of {definition.ordered_values!r}"
        )
    if definition.value_type == "continuous":
        try:
            numeric = float(value)
        except ValueError as err:
            raise ValueError(f"factor {definition.key!r} value must be numeric") from err
        if not math.isfinite(numeric):
            raise ValueError(f"factor {definition.key!r} value must be finite")
