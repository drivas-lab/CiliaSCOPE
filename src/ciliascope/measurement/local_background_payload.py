"""One channel's local background around one cilium, as a measurement payload.

The grown region and the background ring depend only on the cilium masks
and the four lengths that fix them, not on the channel, so they are built
once per cilium and every channel of it is reduced over the same pixels.
:class:`LocalBackgroundEstimate` carries those regions beside one channel's
scalars, and reads as the mapping of those scalars, so the per-cilium row
copies them like any estimator's declared columns.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ciliascope.contracts.background_subtracted_scalars import BACKGROUND_PARAMETER_KEYS
from ciliascope.numerics.intensity.local_background import (
    LocalBackgroundReduction,
    LocalBackgroundRegions,
    local_background_regions,
    local_background_scalars,
)
from ciliascope.numerics.intensity.saturation import ChannelClipping


@dataclass(frozen=True)
class LocalBackgroundGeometry:
    """The four lengths, in micrometres, fixing a cilium's grown region, ring and bins."""

    growth_um: float
    ring_gap_um: float
    ring_width_um: float
    bin_um: float

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, object]) -> LocalBackgroundGeometry:
        """Read and check the four lengths from an estimator's or binding's parameters.

        Each must be a finite real number; the growth and the gap may be
        zero, the ring width and the bin width must be positive. Raises
        ``TypeError`` for a value that is not a real number (booleans
        included) and ``ValueError`` for a missing key or a value out of
        range.
        """

        values: dict[str, float] = {}
        for key in BACKGROUND_PARAMETER_KEYS:
            if key not in parameters:
                raise ValueError(f"local background parameters lack {key!r}")
            raw = parameters[key]
            if not isinstance(raw, Real) or isinstance(raw, bool):
                raise TypeError(f"{key} must be a real number, got {type(raw).__name__}")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite, got {raw!r}")
            values[key] = value
        for key in ("growth_um", "ring_gap_um"):
            if values[key] < 0.0:
                raise ValueError(f"{key} must be non-negative, got {values[key]!r}")
        for key in ("ring_width_um", "bin_um"):
            if values[key] <= 0.0:
                raise ValueError(f"{key} must be positive, got {values[key]!r}")
        return cls(**values)

    def regions(
        self, cilium_label_mask: np.ndarray, current_label: int, pixel_size_um: float
    ) -> LocalBackgroundRegions:
        """Build one cilium's grown region and ring at these lengths."""

        return local_background_regions(
            np.asarray(cilium_label_mask).astype(np.int64, copy=False),
            int(current_label),
            float(pixel_size_um),
            growth_um=self.growth_um,
            ring_gap_um=self.ring_gap_um,
            ring_width_um=self.ring_width_um,
        )


@dataclass(frozen=True)
class LocalBackgroundEstimate(Mapping):
    """One channel reduced over one cilium's grown region and ring.

    As a mapping it holds the channel's scalars by column id; ``regions``
    are the pixels they were taken over, kept so a further channel of the
    same cilium and its binned profile use exactly those pixels.
    """

    geometry: LocalBackgroundGeometry
    regions: LocalBackgroundRegions
    reduction: LocalBackgroundReduction

    @property
    def ring_empty(self) -> bool:
        """True when the background ring held no pixel, so no background was taken."""
        return self.reduction.status == "ring_empty"

    def __getitem__(self, key: str) -> object:
        return self.reduction.scalars[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.reduction.scalars)

    def __len__(self) -> int:
        return len(self.reduction.scalars)


def estimate_local_background(
    geometry: LocalBackgroundGeometry,
    regions: LocalBackgroundRegions,
    image: np.ndarray,
    channel_clipping: ChannelClipping | None,
) -> LocalBackgroundEstimate:
    """Reduce one channel over regions already built for its cilium."""

    return LocalBackgroundEstimate(
        geometry=geometry,
        regions=regions,
        reduction=local_background_scalars(image, regions, channel_clipping),
    )


__all__ = [
    "LocalBackgroundEstimate",
    "LocalBackgroundGeometry",
    "estimate_local_background",
]
