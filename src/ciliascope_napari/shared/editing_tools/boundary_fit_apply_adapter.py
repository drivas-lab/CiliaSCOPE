"""Construction-tool application dispatch for edit-session saves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BoundaryFitApplyAdapter:
    """Apply the active construction tool to the current edit session."""

    closed_contour_section: Any
    cilium_trace_section: Any | None = None

    def apply_to_session(
        self,
        *,
        owner_id: str | None,
        session_instance_id: int,
    ) -> bool | None:
        if owner_id == "closed_contour":
            return bool(
                self.closed_contour_section.apply_to_session_mask(
                    session_instance_id=session_instance_id
                )
            )
        if owner_id == "cilium_trace" and self.cilium_trace_section is not None:
            return bool(
                self.cilium_trace_section.apply_to_session_mask(
                    session_instance_id=session_instance_id
                )
            )
        return None
