"""Schema and merge helpers for predicted cilium base-point sidecars.

Reads native-pixel ``(row, col)`` base coordinates keyed by cilium label from a
supervised child's YAML sidecar, remaps them when labels are renumbered, and merges
them into basal-body annotations without overwriting human decisions or stain
suggestions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope.io.yaml_files import read_yaml

PREDICTED_BASE_SIDE_RESULT_KIND = "predicted_base_side_result"
"""The ``kind`` discriminator stamped into a base-side sidecar."""


@dataclass(frozen=True)
class BaseSideProvenance:
    """Provenance of predicted base points: ``recipe_id``,
    ``base_target_representation``, ``supervised_heads``, and ``checkpoint_sha256``.
    """

    recipe_id: str
    base_target_representation: str
    supervised_heads: tuple[str, ...]
    checkpoint_sha256: str


@dataclass(frozen=True)
class PredictedBaseSide:
    """Per-cilium native-pixel ``(row, col)`` base coordinates and
    ``BaseSideProvenance`` from one run. An absent cilium ID means its centerline
    could not be traced. ``sidecar_path`` is excluded from equality comparison.
    """

    base_coordinates: Mapping[int, tuple[float, float]]
    provenance: BaseSideProvenance
    sidecar_path: Path | None = field(default=None, compare=False)

    def with_cilium_ids_remapped(self, id_map: Mapping[int, int]) -> PredictedBaseSide:
        """Return a copy with cilium IDs renumbered by ``id_map``, dropping cilia absent
        from ``id_map``.
        """

        remap = {int(old): int(new) for old, new in id_map.items()}
        return replace(
            self,
            base_coordinates={
                remap[int(cilium_id)]: coord
                for cilium_id, coord in self.base_coordinates.items()
                if int(cilium_id) in remap
            },
        )

    def restricted_to(self, cilium_ids) -> PredictedBaseSide:
        """Return a copy keeping only ``base_coordinates`` whose cilium ID is in
        ``cilium_ids``.
        """

        keep = {int(value) for value in cilium_ids}
        return replace(
            self,
            base_coordinates={
                int(cilium_id): coord
                for cilium_id, coord in self.base_coordinates.items()
                if int(cilium_id) in keep
            },
        )

    def basal_body_annotations(
        self, *, source_model_profile_id: str
    ) -> tuple[BasalBodyAnnotation, ...]:
        """Convert ``base_coordinates`` to persistent ``status="predicted"``
        ``BasalBodyAnnotation`` records ordered by cilium ID.

        Raises ``ValueError`` if ``source_model_profile_id`` is empty or blank.
        """

        profile = _required_profile_id(source_model_profile_id)
        return tuple(
            BasalBodyAnnotation(
                cilium_id=int(cilium_id),
                status="predicted",
                scope="persistent",
                row_px=float(coord[0]),
                col_px=float(coord[1]),
                source_recipe_id=self.provenance.recipe_id,
                source_model_profile_id=profile,
            )
            for cilium_id, coord in sorted(self.base_coordinates.items())
        )

    def to_payload(self) -> dict[str, object]:
        """The sidecar mapping for these points."""

        return {
            "kind": PREDICTED_BASE_SIDE_RESULT_KIND,
            "base_coordinates": {
                int(cilium_id): [float(coord[0]), float(coord[1])]
                for cilium_id, coord in sorted(self.base_coordinates.items())
            },
            "provenance": {
                "recipe_id": self.provenance.recipe_id,
                "base_target_representation": self.provenance.base_target_representation,
                "supervised_heads": list(self.provenance.supervised_heads),
                "checkpoint_sha256": self.provenance.checkpoint_sha256,
            },
        }


@dataclass(frozen=True)
class BaseSideRunResult:
    """Return value of a base-head cilium runner: ``cilium_instances`` label array
    paired with ``PredictedBaseSide``.
    """

    cilium_instances: np.ndarray
    base_side: PredictedBaseSide


@dataclass(frozen=True)
class PredictedBasePointMerge:
    """Outcome of merging predicted base points: updated ``annotations`` plus ``added``,
    ``updated``, ``kept_human``, and ``kept_suggestion`` counts.
    """

    annotations: dict[int, BasalBodyAnnotation]
    added: int
    updated: int
    kept_human: int
    kept_suggestion: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated)


def merge_predicted_base_points(
    annotations: Mapping[int, BasalBodyAnnotation],
    points: Mapping[int, tuple[float, float]],
    *,
    recipe_id: str,
    source_model_profile_id: str,
) -> PredictedBasePointMerge:
    """Merge predicted ``(row, col)`` base points (px) into a copy of ``annotations``
    without overwriting human or centrosome-stain records.

    Adds records for unannotated cilia and updates earlier model-predicted records
    when changed, leaving cilia absent from ``points`` untouched. Raises
    ``ValueError`` on blank ``source_model_profile_id``.
    """

    from ciliascope.contracts.basal_body_prediction_recipes import (
        is_model_predicted_base_recipe,
    )

    profile = _required_profile_id(source_model_profile_id)
    merged = {int(cilium_id): record for cilium_id, record in annotations.items()}
    added = updated = kept_human = kept_suggestion = 0
    for cilium_id, (row, col) in sorted(points.items()):
        cilium_id = int(cilium_id)
        existing = merged.get(cilium_id)
        if existing is not None and existing.status != "predicted":
            kept_human += 1
            continue
        if existing is not None and not is_model_predicted_base_recipe(
            existing.source_recipe_id
        ):
            kept_suggestion += 1
            continue
        record = BasalBodyAnnotation(
            cilium_id=cilium_id,
            status="predicted",
            scope="persistent",
            row_px=float(row),
            col_px=float(col),
            source_recipe_id=recipe_id,
            source_model_profile_id=profile,
        )
        if existing == record:
            continue
        merged[cilium_id] = record
        if existing is None:
            added += 1
        else:
            updated += 1
    return PredictedBasePointMerge(
        annotations=merged,
        added=added,
        updated=updated,
        kept_human=kept_human,
        kept_suggestion=kept_suggestion,
    )


def _required_profile_id(source_model_profile_id: str) -> str:
    profile = str(source_model_profile_id or "").strip()
    if not profile:
        raise ValueError(
            "a run's base points need the source_model_profile_id of the model "
            "that placed them"
        )
    return profile


@dataclass(frozen=True)
class PredictedPointSources:
    """Counts of predicted basal-body points by model profile (descending count, then
    name, ``None`` last) and centrosome-stain suggestions.
    """

    model_points: tuple[tuple[str | None, int], ...]
    stain_suggestions: int

    @property
    def model_point_count(self) -> int:
        return sum(count for _profile, count in self.model_points)


def predicted_point_sources(
    annotations: Mapping[int, BasalBodyAnnotation],
) -> PredictedPointSources:
    """Count ``status="predicted"`` records in ``annotations`` by model profile vs
    centrosome-stain recipe.
    """

    from ciliascope.contracts.basal_body_prediction_recipes import (
        is_model_predicted_base_recipe,
    )

    by_profile: dict[str | None, int] = {}
    stain = 0
    for record in annotations.values():
        if record.status != "predicted":
            continue
        if is_model_predicted_base_recipe(record.source_recipe_id):
            key = record.source_model_profile_id
            by_profile[key] = by_profile.get(key, 0) + 1
        else:
            stain += 1
    # Named profiles by count, then name; the unrecorded group last.
    named = sorted(
        ((profile, count) for profile, count in by_profile.items() if profile is not None),
        key=lambda item: (-item[1], item[0]),
    )
    unrecorded = [(None, by_profile[None])] if None in by_profile else []
    return PredictedPointSources(model_points=tuple(named + unrecorded), stain_suggestions=stain)


class BaseSideResultInvalid(ValueError):
    """A base-side sidecar is the right kind but cannot be read into values."""

    def __init__(self, sidecar_path: Path, problem: str) -> None:
        super().__init__(f"its base-side record {sidecar_path} {problem}")
        self.sidecar_path = Path(sidecar_path)
        self.problem = problem


def predicted_base_side_from_payload(
    payload: Mapping[str, object], *, sidecar_path: Path | None = None
) -> PredictedBaseSide:
    """Parse a base-side sidecar mapping into ``PredictedBaseSide`` (missing
    ``base_coordinates`` reads as empty).

    Raises ``BaseSideResultInvalid`` on non-positive-int cilium IDs,
    non-finite/non-pair coordinates, missing ``provenance`` keys (``recipe_id``,
    ``base_target_representation``, ``supervised_heads``, ``checkpoint_sha256``), or
    non-list ``supervised_heads``.
    """

    where = Path(sidecar_path) if sidecar_path is not None else Path("<payload>")
    raw_coordinates = payload.get("base_coordinates")
    if raw_coordinates is None:
        raw_coordinates = {}
    if not isinstance(raw_coordinates, Mapping):
        raise BaseSideResultInvalid(
            where, "is malformed: base_coordinates must map each cilium id to a row and a column"
        )
    coordinates: dict[int, tuple[float, float]] = {}
    for cilium_id, coord in raw_coordinates.items():
        if isinstance(cilium_id, bool) or not isinstance(cilium_id, int) or cilium_id < 1:
            raise BaseSideResultInvalid(where, f"names cilium id {cilium_id!r}, not a label")
        if not isinstance(coord, (list, tuple)) or len(coord) != 2:
            raise BaseSideResultInvalid(
                where, f"gives cilium {cilium_id} a base point that is not a row and a column"
            )
        values = []
        for value in coord:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise BaseSideResultInvalid(
                    where, f"gives cilium {cilium_id} a non-numeric base coordinate"
                )
            if not math.isfinite(float(value)):
                raise BaseSideResultInvalid(
                    where, f"gives cilium {cilium_id} a non-finite base coordinate"
                )
            values.append(float(value))
        coordinates[int(cilium_id)] = (values[0], values[1])
    raw_provenance = payload.get("provenance")
    if not isinstance(raw_provenance, Mapping):
        raise BaseSideResultInvalid(where, "records no provenance for its base points")
    missing = [
        key
        for key in ("recipe_id", "base_target_representation", "supervised_heads", "checkpoint_sha256")
        if raw_provenance.get(key) in (None, "")
    ]
    if missing:
        raise BaseSideResultInvalid(
            where, f"lacks the provenance fields {', '.join(sorted(missing))}"
        )
    heads = raw_provenance["supervised_heads"]
    if isinstance(heads, str) or not isinstance(heads, (list, tuple)):
        raise BaseSideResultInvalid(where, "must list supervised_heads")
    return PredictedBaseSide(
        base_coordinates=coordinates,
        provenance=BaseSideProvenance(
            recipe_id=str(raw_provenance["recipe_id"]),
            base_target_representation=str(raw_provenance["base_target_representation"]),
            supervised_heads=tuple(str(head) for head in heads),
            checkpoint_sha256=str(raw_provenance["checkpoint_sha256"]),
        ),
        sidecar_path=sidecar_path,
    )


def read_predicted_base_side(sidecar_path: str | Path) -> PredictedBaseSide | None:
    """Read a base-side YAML sidecar, returning ``None`` if its ``kind`` is not
    ``predicted_base_side_result`` or raising ``BaseSideResultInvalid`` if malformed.
    """

    path = Path(sidecar_path)
    payload = read_yaml(path)
    if not isinstance(payload, Mapping) or payload.get("kind") != PREDICTED_BASE_SIDE_RESULT_KIND:
        return None
    return predicted_base_side_from_payload(payload, sidecar_path=path)


__all__ = [
    "PREDICTED_BASE_SIDE_RESULT_KIND",
    "BaseSideProvenance",
    "BaseSideResultInvalid",
    "BaseSideRunResult",
    "PredictedBaseSide",
    "PredictedBasePointMerge",
    "PredictedPointSources",
    "merge_predicted_base_points",
    "predicted_point_sources",
    "predicted_base_side_from_payload",
    "read_predicted_base_side",
]
