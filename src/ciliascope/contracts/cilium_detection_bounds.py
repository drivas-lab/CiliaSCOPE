"""The length span a detection must fall inside to be kept as a cilium.

The rule this declares (reject detections too short or too long to be a
cilium, before parentage is resolved) is implemented by
:func:`ciliascope.inference.postprocess.cilium_length_bounds.drop_cilia_outside_length_bounds`
and applied by
:func:`ciliascope.inference.postprocess.cilium_detection_bounds.apply_cilium_length_bounds`.
The span and the record of one pass live here, in the contract layer,
because a sample package carries the record: what bound the run was made
under is part of the package's provenance, and a package must be readable
without importing the measurement stack.

The span is set by the person running inference, with
:data:`MINIMUM_CILIUM_LENGTH_UM` (zero) and :data:`MAXIMUM_CILIUM_LENGTH_UM`
(10 µm) as its defaults; the reason for each is stated beside it. A person
can raise the floor.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

# The default shortest length a detection can have and still be kept as a
# cilium, in µm: none. Speckle, fragments and stained puncta are removed by
# area before this bound runs (the 0.80 µm² floor of the default cilium
# instance filter), so a length floor on top of it removes mostly real short
# cilia, undercounting cilia and percent ciliated. Scored on the held-out
# folds of the lab corpus, adding a 1 µm length floor to that area floor
# lowered F1 at IoU 0.5 by 0.1 to 1.1 points in each of four trained model
# families, removed half to three quarters of the annotated cilia under 1 µm
# that the model found, and left each field about 0.3 to 0.6 cilia further
# short of the annotated count, while removing few false objects. It also
# moves the length distribution: at 0.05 and 0.09 µm/px a cilium of about
# 1 µm passes the measurement's cilium shape check and carries a length,
# which such a floor would remove.
MINIMUM_CILIUM_LENGTH_UM = 0.0

# The default longest length a detection can have and still be kept as a
# cilium, in µm. A mammalian primary cilium is on the order of 1 to 5 µm
# long and reaches about 10 µm in some neurons and photoreceptors, so the
# ceiling is the extreme of the biological range rather than the top of the
# typical band; a detection well over it is a debris fibre or two merged
# structures.
# Cutting at 5 µm would discard real cilia: clonal slides imaged for this
# work carry objects between 5 and 6.6 µm at straightness above 0.94.
MAXIMUM_CILIUM_LENGTH_UM = 10.0

LENGTH_ESTIMATOR_RAW_CHORD = "raw_chord"
"""Identifier for the quantity the detection bound compares against.

The bound runs at inference time, before any measurement profile has been
chosen, so it uses the raw skeleton chord length (the summed pixel-to-pixel
step length along the traced centerline, in µm) rather than a profile's own
length estimator. The two differ: a smoothing estimator shortens a staircased
skeleton, so a detection near the floor can fall on either side depending on
which quantity is compared. Under this estimator the floor is compared to the
chord as it is and the ceiling is widened by
:data:`RAW_CHORD_MAXIMUM_OVERESTIMATE`, so that no object whose true length
lies inside the span is dropped. Recording the estimator with the bound is
what lets a reader of a package tell which quantity decided.
"""

# The most a raw chord length can exceed the true length of the line it
# traces. An 8-connected skeleton of a straight segment at angle θ to the
# pixel rows (0 ≤ θ ≤ 45°) takes, per unit of true length, sin θ diagonal
# steps of √2 and (cos θ − sin θ) axial steps of 1, so its chord is
# cos θ + (√2 − 1)·sin θ times the true length. That factor is 1 along a row
# or a diagonal and largest at tan θ = √2 − 1 (22.5°), where it equals
# sqrt(4 − 2·√2) ≈ 1.0824; a curve is a chain of such segments and inherits
# the same bound. The chord never falls short of the true length, so a chord
# under the floor means a true length under the floor and the floor compares
# the chord directly, while the ceiling is multiplied by this factor so an
# object is dropped as too long only when even the least overstated reading
# of its chord puts its true length past the ceiling. Neither bound can then
# drop a cilium whose true length lies inside the span, to within the pixel
# step a skeleton can place an endpoint by; the price is that a straight
# object up to this factor over the ceiling is kept.
RAW_CHORD_MAXIMUM_OVERESTIMATE = math.sqrt(4.0 - 2.0 * math.sqrt(2.0))


@dataclass(frozen=True)
class CiliumLengthBounds:
    """The span a detection must fall inside, defaulting to the documented one.

    Neither this type nor
    :func:`~ciliascope.inference.postprocess.cilium_length_bounds.drop_cilia_outside_length_bounds`
    carries a ``None`` option: an unbounded ceiling would admit merged paths
    and debris fibres as long cilia.

    Attributes
    ----------
    minimum_length_um : float
        The floor, in µm; finite and zero or more. Zero keeps every
        detection however short, because no chord length is under it.
    maximum_length_um : float
        The ceiling, in µm; finite and greater than the floor, or no
        detection could be kept and the bound would mean nothing.
    """

    minimum_length_um: float = MINIMUM_CILIUM_LENGTH_UM
    maximum_length_um: float = MAXIMUM_CILIUM_LENGTH_UM

    def __post_init__(self) -> None:
        for name in ("minimum_length_um", "maximum_length_um"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number in µm, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite length in µm, got {value!r}")
        if float(self.minimum_length_um) < 0.0:
            raise ValueError(
                "minimum_length_um must be zero or more, got "
                f"{self.minimum_length_um!r}"
            )
        if float(self.maximum_length_um) <= float(self.minimum_length_um):
            raise ValueError(
                "maximum_length_um must exceed minimum_length_um, got "
                f"maximum={self.maximum_length_um!r} "
                f"minimum={self.minimum_length_um!r}"
            )
        object.__setattr__(self, "minimum_length_um", float(self.minimum_length_um))
        object.__setattr__(self, "maximum_length_um", float(self.maximum_length_um))


@dataclass(frozen=True)
class CiliumLengthBoundsReport:
    """What one detection-bound pass applied, and what it removed.

    A consumer holding no report is not looking at a pass that dropped
    nothing: it is looking at an artifact built with no bound applied at all.
    Those are different facts, so the absence stays ``None`` rather than being
    filled with empty tuples.

    Attributes
    ----------
    minimum_length_um : float
        The floor the pass applied, in µm.
    maximum_length_um : float
        The ceiling the pass applied, in µm, before widening by
        :data:`RAW_CHORD_MAXIMUM_OVERESTIMATE`.
    length_estimator : str
        The quantity compared against the bounds,
        :data:`LENGTH_ESTIMATOR_RAW_CHORD`.
    dropped_below_floor_ids : tuple[int, ...]
        Labels of the detections dropped as too short, as they were
        *before* renumbering, because those are the ids the run's own
        sidecar and log use.
    dropped_above_ceiling_ids : tuple[int, ...]
        Labels of the detections dropped as too long, before renumbering.
    id_map : dict[int, int]
        Surviving original label → new label. The working detail of one
        pass; not serialised, because a package holds only survivors and
        nothing downstream can act on an id absent from every array.
    """

    minimum_length_um: float
    maximum_length_um: float
    length_estimator: str
    dropped_below_floor_ids: tuple[int, ...]
    dropped_above_ceiling_ids: tuple[int, ...]
    id_map: dict[int, int] = field(default_factory=dict, compare=False)

    @property
    def dropped_below_floor_count(self) -> int:
        return len(self.dropped_below_floor_ids)

    @property
    def dropped_above_ceiling_count(self) -> int:
        return len(self.dropped_above_ceiling_ids)

    @property
    def dropped_anything(self) -> bool:
        return bool(self.dropped_below_floor_ids or self.dropped_above_ceiling_ids)

    def to_dict(self) -> dict[str, object]:
        """The report as plain values for a manifest provenance block."""

        return {
            "minimum_length_um": float(self.minimum_length_um),
            "maximum_length_um": float(self.maximum_length_um),
            "length_estimator": str(self.length_estimator),
            "dropped_below_floor_ids": [
                int(value) for value in self.dropped_below_floor_ids
            ],
            "dropped_above_ceiling_ids": [
                int(value) for value in self.dropped_above_ceiling_ids
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> CiliumLengthBoundsReport:
        """Rebuild a report from a provenance block.

        Every field is required. A block missing one of them is a partially
        written record, and reading it as a complete report would claim a
        bound was applied on terms nobody recorded.
        """

        if not isinstance(payload, Mapping):
            raise TypeError(
                "cilium length bounds record must be a mapping, got "
                f"{type(payload).__name__}"
            )
        missing = [
            key
            for key in (
                "minimum_length_um",
                "maximum_length_um",
                "length_estimator",
                "dropped_below_floor_ids",
                "dropped_above_ceiling_ids",
            )
            if payload.get(key) is None
        ]
        if missing:
            raise ValueError(
                "cilium length bounds record is missing " + ", ".join(sorted(missing))
            )
        return cls(
            minimum_length_um=float(payload["minimum_length_um"]),  # type: ignore[arg-type]
            maximum_length_um=float(payload["maximum_length_um"]),  # type: ignore[arg-type]
            length_estimator=str(payload["length_estimator"]),
            dropped_below_floor_ids=tuple(
                int(value) for value in payload["dropped_below_floor_ids"]  # type: ignore[union-attr]
            ),
            dropped_above_ceiling_ids=tuple(
                int(value) for value in payload["dropped_above_ceiling_ids"]  # type: ignore[union-attr]
            ),
        )


__all__ = [
    "LENGTH_ESTIMATOR_RAW_CHORD",
    "MAXIMUM_CILIUM_LENGTH_UM",
    "MINIMUM_CILIUM_LENGTH_UM",
    "RAW_CHORD_MAXIMUM_OVERESTIMATE",
    "CiliumLengthBounds",
    "CiliumLengthBoundsReport",
]
