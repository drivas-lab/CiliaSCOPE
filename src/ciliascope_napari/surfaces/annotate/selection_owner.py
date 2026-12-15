"""AnnotateSelection: the default CanvasOwner.

Wraps the existing target-arming logic from AnnotateTargetRouter behind
the CanvasOwner protocol. When no modal tool owns the canvas, this owner
keeps the target mask layer active in pan_zoom for click-to-select.
"""

from __future__ import annotations

from typing import Any

from ciliascope_napari.shared.interaction.controller import (
    LayerSpec,
    OwnershipContext,
)


class AnnotateSelectionOwner:
    """Default canvas owner: target mask active in pan_zoom."""

    def __init__(self, *, router: Any) -> None:
        self._router = router

    @property
    def owner_id(self) -> str:
        return "annotate_selection"

    def begin(self, ctx: OwnershipContext) -> bool:
        target = ctx.target
        if target is None:
            target = getattr(self._router, "_state", None)
            if target is not None:
                target = getattr(target, "active_annotate_target", None)
        if target in {"cilium", "nucleus"}:
            self._router.arm_selection_target(target)
        return True

    def cancel(self) -> None:
        pass

    def finalize(self) -> None:
        pass

    def on_escape(self) -> bool:
        if self._router.can_cancel_annotate_tool_state():
            self._router.cancel_active_tool_state()
            return True
        state = getattr(self._router, "_state", None)
        selected_ids = tuple(getattr(state, "selected_ids", ()) or ())
        if selected_ids:
            self._router.clear_annotate_selection()
            return True
        return False

    def clear_selection(self) -> None:
        """Clear the current Annotate selection through the router."""

        self._router.clear_annotate_selection()

    def active_layer_spec(self) -> LayerSpec | None:
        target = getattr(
            getattr(self._router, "_state", None),
            "active_annotate_target",
            None,
        )
        if target is None:
            return None
        layer = self._router.target_layer_for(target)
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="pan_zoom")
