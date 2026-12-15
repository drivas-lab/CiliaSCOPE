"""The record of the nucleus size filter a predicted nucleus mask was stored under.

Find objects filters a nucleus prediction before it becomes the editable
nucleus mask: a nucleus smaller than the minimum diameter is dropped, and,
when edge recovery is on, a nucleus cut by the image border is judged by the
diameter of a circle fitted to its visible outline rather than by the part
of it in frame. A folder run applies the same filter before cilia are linked
to nuclei, and the package it writes records the settings the filter ran
with and how many nuclei it removed, so a reader can tell the editable mask
from the model's own output beside it.

The record lives in the contract layer because a sample package carries it,
and a package must be readable without importing the inference stack. Its
absence means no filter ran, which is a different fact from a filter that
removed nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

_FIELDS = (
    "minimum_diameter_um",
    "maximum_diameter_um",
    "recover_edge_truncated",
    "minimum_visible_arc_angle_deg",
    "nuclei_removed",
)


def _positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class NucleusSizeFilterRecord:
    """The settings one nucleus size filter ran with, and how many nuclei it removed.

    Attributes
    ----------
    minimum_diameter_um : float
        Nuclei smaller than this diameter, in µm, are dropped; finite and
        positive.
    maximum_diameter_um : float | None
        Upper diameter bound in µm, at least the minimum; ``None`` when no
        upper bound was set.
    recover_edge_truncated : bool
        Whether a nucleus cut by the image border was judged by the diameter
        of a circle fitted to its visible outline.
    minimum_visible_arc_angle_deg : float
        The arc, in degrees (0 to 360), a border-cut nucleus needed in frame
        to be judged by its fitted diameter. Recorded whether or not
        recovery was on, as the filter was given it.
    nuclei_removed : int
        The nuclei the filter dropped, counted after each label was made one
        connected piece.
    """

    minimum_diameter_um: float
    maximum_diameter_um: float | None
    recover_edge_truncated: bool
    minimum_visible_arc_angle_deg: float
    nuclei_removed: int

    def __post_init__(self) -> None:
        minimum = _positive_finite("minimum_diameter_um", self.minimum_diameter_um)
        if self.maximum_diameter_um is not None:
            maximum = _positive_finite("maximum_diameter_um", self.maximum_diameter_um)
            if maximum < minimum:
                raise ValueError(
                    "maximum_diameter_um must be at least minimum_diameter_um, got "
                    f"maximum={self.maximum_diameter_um!r} minimum={self.minimum_diameter_um!r}"
                )
        if not isinstance(self.recover_edge_truncated, bool):
            raise ValueError(
                f"recover_edge_truncated must be a bool, got {self.recover_edge_truncated!r}"
            )
        arc = _positive_finite("minimum_visible_arc_angle_deg", self.minimum_visible_arc_angle_deg)
        if arc > 360.0:
            raise ValueError(
                "minimum_visible_arc_angle_deg must be at most 360, got "
                f"{self.minimum_visible_arc_angle_deg!r}"
            )
        if (
            isinstance(self.nuclei_removed, bool)
            or not isinstance(self.nuclei_removed, int)
            or self.nuclei_removed < 0
        ):
            raise ValueError(
                f"nuclei_removed must be a count of nuclei, got {self.nuclei_removed!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "minimum_diameter_um": float(self.minimum_diameter_um),
            "maximum_diameter_um": (
                None if self.maximum_diameter_um is None else float(self.maximum_diameter_um)
            ),
            "recover_edge_truncated": bool(self.recover_edge_truncated),
            "minimum_visible_arc_angle_deg": float(self.minimum_visible_arc_angle_deg),
            "nuclei_removed": int(self.nuclei_removed),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> NucleusSizeFilterRecord:
        """Rebuild a record from a manifest block.

        Every field is required, ``maximum_diameter_um`` as an explicit
        ``None`` when no upper bound was set, and no other field is
        accepted: a block missing a setting does not say what filter ran,
        and one carrying an unknown setting describes a filter this reader
        does not know.
        """

        if not isinstance(payload, Mapping):
            raise TypeError(
                f"nucleus size filter record must be a mapping, got {type(payload).__name__}"
            )
        missing = sorted(key for key in _FIELDS if key not in payload)
        if missing:
            raise ValueError("nucleus size filter record is missing " + ", ".join(missing))
        unknown = sorted(str(key) for key in payload if key not in _FIELDS)
        if unknown:
            raise ValueError("nucleus size filter record has unknown " + ", ".join(unknown))
        return cls(
            minimum_diameter_um=payload["minimum_diameter_um"],  # type: ignore[arg-type]
            maximum_diameter_um=payload["maximum_diameter_um"],  # type: ignore[arg-type]
            recover_edge_truncated=payload["recover_edge_truncated"],  # type: ignore[arg-type]
            minimum_visible_arc_angle_deg=payload["minimum_visible_arc_angle_deg"],  # type: ignore[arg-type]
            nuclei_removed=payload["nuclei_removed"],  # type: ignore[arg-type]
        )


__all__ = ["NucleusSizeFilterRecord"]
