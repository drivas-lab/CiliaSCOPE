"""Qt-free per-control view state shared across review surfaces.

A control-state policy computes, for each widget control, whether it is
enabled, whether it is visible, and the tooltip that explains its current
state. The per-surface policies (Link, Basal) differ in their control sets
and gating inputs, but they all express each control as the same frozen
``(enabled, visible, tooltip)`` triple. That triple lives here so the two
surfaces share one container rather than each declaring its own.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WidgetControlState:
    enabled: bool
    visible: bool | None = None
    tooltip: str = ""
