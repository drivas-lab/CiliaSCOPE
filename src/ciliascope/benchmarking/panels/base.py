"""Shared panel result contracts and threshold helpers."""

from __future__ import annotations

from dataclasses import dataclass, field


def threshold_suffix(threshold: float) -> str:
    """Format an IoU fraction as ``iou<pct>`` with rounded integer percentage
    zero-padded to 2+ digits.
    """
    return f"iou{int(round(float(threshold) * 100)):02d}"


def threshold_percent_suffix(threshold: float) -> str:
    """Format an IoU fraction as a rounded integer percentage zero-padded to 2+ digits."""
    return f"{int(round(float(threshold) * 100)):02d}"


@dataclass(frozen=True)
class PanelEvaluation:
    """Panel evaluation container holding shallow-copied ``metrics``, ``statuses``, and
    ``provenance`` dicts.
    """

    metrics: dict[str, float]
    statuses: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(self, "statuses", dict(self.statuses))
        object.__setattr__(self, "provenance", dict(self.provenance))
