"""Canvas owners for modal tools.

Each owner wraps an existing section's lifecycle behind the CanvasOwner
protocol. Instantiated in the widget composition root; registered in
_tool_owners so the dispatch handler routes activation through the
controller.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ciliascope_napari.shared.interaction.controller import (
    LayerSpec,
    OwnershipContext,
)


class SmartAddOwner:
    """Canvas owner for click-add mode."""

    def __init__(self, *, coordinator: Any, pane: Any) -> None:
        self._coordinator = coordinator
        self._pane = pane

    @property
    def owner_id(self) -> str:
        return "smart_add"

    def begin(self, ctx: OwnershipContext) -> bool:
        self._coordinator.activate_smart_add(self._pane)
        return True

    def cancel(self) -> None:
        self._coordinator.deactivate_smart_add()

    def finalize(self) -> None:
        self.cancel()

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        provider = getattr(self._coordinator, "smart_add_active_layer_spec", None)
        return provider() if callable(provider) else None


class LivewireOutlineOwner:
    """Canvas owner for livewire anchor placement."""

    def __init__(self, *, coordinator: Any, pane: Any) -> None:
        self._coordinator = coordinator
        self._pane = pane

    @property
    def owner_id(self) -> str:
        return "livewire_outline"

    def begin(self, ctx: OwnershipContext) -> bool:
        self._coordinator.activate_livewire_outline(self._pane)
        return True

    def cancel(self) -> None:
        self._coordinator.cancel_livewire_outline()

    def finalize(self) -> None:
        self.cancel()

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        provider = getattr(
            self._coordinator,
            "livewire_outline_active_layer_spec",
            None,
        )
        return provider() if callable(provider) else None


class ClosedContourOwner:
    """Canvas owner for closed-contour nucleus vertex placement."""

    def __init__(self, *, section: Any) -> None:
        self._section = section

    @property
    def owner_id(self) -> str:
        return "closed_contour"

    def begin(self, ctx: OwnershipContext) -> bool:
        self._section.activate_vertices_layer()
        return True

    def cancel(self) -> None:
        self._section.clear_transient_input()

    def finalize(self) -> None:
        self.cancel()

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        layer = self._section.vertices_layer
        if layer is None:
            return None
        mode = getattr(self._section, "active_layer_mode", "add")
        return LayerSpec(layer=layer, mode=mode)


class CiliumTraceOwner:
    """Canvas owner for ordered cilium trace point placement."""

    def __init__(self, *, section: Any, edit_session_active: Any) -> None:
        self._section = section
        self._edit_session_active = edit_session_active

    @property
    def owner_id(self) -> str:
        return "cilium_trace"

    def begin(self, ctx: OwnershipContext) -> bool:
        if ctx.target != "cilium":
            return False
        if not bool(self._edit_session_active()):
            return False
        self._section.sync_width_to_brush(refresh=False)
        self._section.ensure_points_layer()
        self._section.refresh_preview()
        return True

    def cancel(self) -> None:
        self._section.clear_transient_input()

    def finalize(self) -> None:
        self.cancel()

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        layer = self._section.points_layer
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="add")


class InstanceEditOwner:
    """Canvas owner for the InstanceEditSection's pane-hosted Merge / Split flow."""

    def __init__(self, *, section: Any, pane_by_role: dict[str, Any]) -> None:
        self._section = section
        self._pane_by_role = pane_by_role
        self._pending_role: str | None = None

    def set_pending_role(self, role: str) -> None:
        self._pending_role = role

    @property
    def owner_id(self) -> str:
        return "instance_edit"

    def begin(self, ctx: OwnershipContext) -> bool:
        role = self._pending_role
        pane = self._pane_by_role.get(role or "")
        if role not in {"merge", "split"} or pane is None:
            # Instance editing lives only in the Merge and Split panes; with
            # no pane to host it there is nothing to show, so refuse.
            return False
        pane.host(self._section)
        self._section.set_pane_role(role)
        if role == "split":
            if not self._section.activate_for_split():
                return False
        return True

    def cancel(self) -> None:
        self._section.cancel_split()
        self._pending_role = None

    def finalize(self) -> None:
        self._pending_role = None

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        if self._pending_role == "split":
            layer = getattr(self._section, "split_line_layer", None)
            if layer is not None:
                return LayerSpec(layer=layer, mode="add_path")
        return None


class EditSessionOwner:
    """Canvas owner for brush/erase/fill edit sessions."""

    def __init__(self, *, coordinator: Any) -> None:
        self._coordinator = coordinator

    @property
    def owner_id(self) -> str:
        return "edit_session"

    def begin(self, ctx: OwnershipContext) -> bool:
        return True

    def cancel(self, reason: str = "") -> None:
        if reason.startswith("tool switch") and self._coordinator.object_edit_is_active:
            self._coordinator.suspend_object_edit_canvas_owner()
            return
        if reason in {"tool switch:closed_contour", "tool switch:cilium_trace"}:
            self._coordinator.suspend_session_canvas_owner_for_boundary_fit()
            return
        self._coordinator.cancel_if_active(release_canvas_owner=False)

    def finalize(self) -> None:
        pass

    def on_escape(self) -> bool:
        return False

    def active_layer_spec(self) -> LayerSpec | None:
        if self._coordinator.object_edit_is_active:
            layer = self._coordinator.object_edit_layer
            if layer is None:
                return None
            selected_label = 1 if self._coordinator.active_tool_name == "Brush" else None
            return LayerSpec(
                layer=layer,
                mode=self._coordinator.expected_layer_mode,
                selected_label=selected_label,
            )
        session = self._coordinator.session
        if not session.is_active or session.layer is None:
            return None
        selected_label = (
            session.instance_id if self._coordinator.active_tool_name == "Brush" else None
        )
        return LayerSpec(
            layer=session.layer,
            mode=self._coordinator.expected_layer_mode,
            selected_label=selected_label,
        )


class LinkReviewOwner:
    """Canvas owner for parent-link review mode."""

    def __init__(self, *, section: Any) -> None:
        self._section = section

    @property
    def owner_id(self) -> str:
        return "link_review"

    def begin(self, ctx: OwnershipContext) -> bool:
        return self._section.is_enabled

    def cancel(self) -> None:
        if hasattr(self._section, "clear_pending_anchor"):
            self._section.clear_pending_anchor()
        if hasattr(self._section, "disable_review"):
            self._section.disable_review()

    def finalize(self) -> None:
        self.cancel()

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        if not getattr(self._section, "is_enabled", False):
            return None
        state = getattr(self._section, "state", None)
        if state is None:
            return None
        if getattr(self._section, "pending_cilium_id", None) is not None:
            layer = state.layers.nucleus_mask_layer
        else:
            layer = state.layers.mask_layer
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="pick")


class BasalBodyReviewOwner:
    """Canvas owner for basal body point placement (light ownership)."""

    _EXIT_REASONS: ClassVar[dict[str, str]] = {
        "escape": "esc",
        "sample load": "sample_load",
        "tab switch": "tab_switch",
    }

    def __init__(self, *, section: Any) -> None:
        self._section = section

    @property
    def owner_id(self) -> str:
        return "basal_body_review"

    def begin(self, ctx: OwnershipContext) -> bool:
        return self._section.is_enabled

    def cancel(self, *, reason: str = "done") -> None:
        if hasattr(self._section, "_disable_internal"):
            self._section._disable_internal(reason=self._EXIT_REASONS.get(reason, reason))

    def finalize(self) -> None:
        pass

    def on_escape(self) -> bool:
        return True

    def active_layer_spec(self) -> LayerSpec | None:
        if not getattr(self._section, "is_place_mode_active", False):
            return None
        layer_getter = getattr(self._section, "_click_callback_layer", None)
        layer = layer_getter() if callable(layer_getter) else None
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="pan_zoom")
