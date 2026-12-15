"""Annotate workflow coordination for the napari widget."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import set_selected_label
from ciliascope_napari.shared.overlays.object_projection_ui import (
    active_nucleus_projection_is_read_only,
)
from ciliascope_napari.surfaces.annotate.edit_session.add_new_gate import add_new_blocker
from ciliascope_napari.surfaces.annotate.instance_ops.nucleus_object_editor import (
    SELECT_NUCLEUS_OBJECT_REASON,
)
from ciliascope_napari.surfaces.annotate.palette.tool_palette import ToolHandler
from ciliascope_napari.surfaces.annotate.workflow_controller import AnnotateMode


class _WidgetAttribute:
    """Read-only view of the same-named attribute on the dock widget.

    The dock builds most of these after the coordinator exists, so each
    access looks the attribute up afresh instead of capturing it once.
    """

    __slots__ = ("_name",)

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return getattr(instance._widget, self._name)


class AnnotateWorkflowCoordinator:
    """Owns Annotate workflow policy and palette tool ownership."""

    def __init__(self, widget: Any) -> None:
        self._widget = widget
        self._tool_owners: dict[str, Any] = {}

    @property
    def palette_owners(self) -> dict[str, Any]:
        return self._tool_owners

    state = _WidgetAttribute()
    viewer = _WidgetAttribute()
    annotate_workflow_controller = _WidgetAttribute()
    _edit_session_coord = _WidgetAttribute()
    _target_router = _WidgetAttribute()
    _mask_coordinator = _WidgetAttribute()
    workflow_tabs = _WidgetAttribute()
    workflow_tab_indices = _WidgetAttribute()
    annotate_section = _WidgetAttribute()

    def _sub_section_is_active(self, key: str) -> bool:
        """Whether ``key`` is the section in front of the user inside Masks."""

        return (
            self.workflow_tabs.currentIndex() == self.workflow_tab_indices.get("Annotate")
            and self.annotate_section.active_sub_section() == key
        )

    @property
    def _last_workflow_tab_index(self) -> int:
        return self._widget._last_workflow_tab_index

    @_last_workflow_tab_index.setter
    def _last_workflow_tab_index(self, value: int) -> None:
        self._widget._last_workflow_tab_index = int(value)

    @property
    def _reverting_workflow_tab(self) -> bool:
        return bool(self._widget._reverting_workflow_tab)

    @_reverting_workflow_tab.setter
    def _reverting_workflow_tab(self, value: bool) -> None:
        self._widget._reverting_workflow_tab = bool(value)

    @property
    def show_active_mask_only_checkbox(self) -> Any | None:
        return getattr(self._widget, "show_active_mask_only_checkbox", None)

    def set_transient_status(self, message: str) -> None:
        self._widget.set_transient_status(message)

    target_radio = _WidgetAttribute()
    selection_panel = _WidgetAttribute()
    multi_instance_actions_panel = _WidgetAttribute()
    _annotate_tab_content = _WidgetAttribute()
    _annotate_tab_layout = _WidgetAttribute()
    theme_broker = _WidgetAttribute()
    status_label = _WidgetAttribute()

    interaction_controller = _WidgetAttribute()
    _edit_session_owner = _WidgetAttribute()
    _link_review_owner = _WidgetAttribute()
    _basal_body_review_owner = _WidgetAttribute()

    tool_palette = _WidgetAttribute()
    _tool_panes = _WidgetAttribute()
    _target_tool_handlers = _WidgetAttribute()
    _add_tool_handlers_by_target = _WidgetAttribute()
    _selection_tool_handlers_by_target = _WidgetAttribute()
    _tool_hooks_by_name = _WidgetAttribute()

    _smart_add_coordinator = _WidgetAttribute()
    _livewire_tool = _WidgetAttribute()
    _boundary_fit_apply_adapter = _WidgetAttribute()
    livewire_section = _WidgetAttribute()
    closed_contour_section = _WidgetAttribute()
    cilium_trace_section = _WidgetAttribute()
    instance_edit_section = _WidgetAttribute()
    nucleus_object_editor = _WidgetAttribute()
    _workspace_undo_coord = _WidgetAttribute()
    _lifecycle = _WidgetAttribute()

    selection_overlay = _WidgetAttribute()
    linking_section = _WidgetAttribute()
    basal_body_section = _WidgetAttribute()

    def _handle_escape_shortcut(self) -> None:
        if self.basal_body_section.is_place_mode_active:
            self.basal_body_section.exit_place_mode(reason="esc")
            return
        if self._sub_section_is_active("links") and (
            self.linking_section.pending_cilium_id is not None
            or self.linking_section.pending_nucleus_id is not None
        ):
            self.linking_section.clear_pending_anchor()
            return
        if (
            self.interaction_controller.is_owner("link_review")
            and self.interaction_controller.handle_escape()
        ):
            return
        if (
            self.interaction_controller.is_owner("cilium_trace")
            and self.interaction_controller.handle_escape()
        ):
            return
        if (
            self._target_router.active_tool_is("Click-add")
            and self._smart_add_coordinator.can_reject_latest_smart_add()
        ):
            self._smart_add_coordinator.reject_last_smart_add()
            return
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            # Escape never discards strokes; only Discard does. An edit with
            # nothing drawn in it is ended.
            if self._edit_session_coord.escape_keeps_the_edit():
                self._leave_active_session_tool()
            else:
                self._edit_session_coord.session_footer.cancel_requested.emit()
            return
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL:
            self._exit_annotate_workflow_to_neutral("esc")
            return
        if (
            self._target_router.active_tool_is("Outline")
            and self.livewire_section.state == "tracing"
        ):
            self._livewire_tool.cancel_livewire_outline()
            self._livewire_tool.clear_livewire_preview()
            return
        if self._target_router.can_cancel_annotate_tool_state():
            self._target_router.cancel_active_tool_state()

    def _leave_active_session_tool(self) -> None:
        """Put down the active tool of an open edit and keep its strokes.

        Brush, Erase and Fill return the layer to ``pan_zoom``. Click-add
        stops listening for clicks. Fit points drops the points placed for
        a boundary not yet fitted, which are not pixels, and hands the
        canvas back to the edit. The edit stays open for Save or Discard.
        """
        from ciliascope_napari.shared.interaction.controller import OwnershipContext

        if self._target_router.active_tool_is("Click-add"):
            self._smart_add_coordinator.deactivate_smart_add()
        if self.interaction_controller.current_owner_id == "closed_contour":
            self.interaction_controller.request_ownership(
                self._edit_session_owner,
                OwnershipContext(),
            )
        self._edit_session_coord.leave_active_tool()
        self.tool_palette.render(active_tool_name=None)
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _cancel_active_annotate_tool(self) -> None:
        self.interaction_controller.force_cancel("stop active tool")
        self._target_router.cancel_active_tool_state()
        if (
            self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL
            and not self._edit_session_coord.session.is_active
            and not self._edit_session_coord.object_edit_is_active
        ):
            self._exit_annotate_workflow_to_neutral("esc")

    def _finish_annotate_workflow_from_strip(self) -> None:
        if self.annotate_workflow_controller.current_mode is AnnotateMode.NEUTRAL:
            return
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            self._edit_session_coord.session_footer.done_requested.emit()
        else:
            self._exit_annotate_workflow_to_neutral("done")

    def _exit_annotate_workflow_after_edit_session_done(self) -> None:
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            return
        self._return_annotate_workflow_after_session_exit(
            reason="done",
            discard=False,
        )

    def _prepare_boundary_fit_session_save(self) -> bool:
        """Let an active point-fit tool render before footer Save commits."""
        if not self._edit_session_coord.session.is_active:
            return True
        owner_id = self.interaction_controller.current_owner_id
        session_instance_id = self._edit_session_coord.session.instance_id
        applied = self._boundary_fit_apply_adapter.apply_to_session(
            owner_id=owner_id,
            session_instance_id=session_instance_id,
        )
        if applied is not None:
            return bool(applied) and self._smart_add_coordinator.prepare_session_save()
        return self._smart_add_coordinator.prepare_session_save()

    def only_a_click_add_proposal_is_pending(self) -> bool:
        """Whether the open edit's only change is a click-added object as proposed."""

        return self._smart_add_coordinator.pending_candidate_is_as_proposed()

    def _exit_annotate_workflow_after_edit_session_discard(self) -> None:
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            return
        self._smart_add_coordinator.clear_pending_add_candidate()
        self._return_annotate_workflow_after_session_exit(
            reason="esc",
            discard=True,
        )

    def _return_annotate_workflow_after_session_exit(
        self,
        *,
        reason: str,
        discard: bool,
    ) -> None:
        mode = self.annotate_workflow_controller.current_mode
        if mode is AnnotateMode.ADD_NEW and discard:
            self.state.selection.clear_selection(clear_target=False)
            self._exit_annotate_workflow_to_neutral(reason)
            return
        selected_ids = tuple(
            int(value)
            for value in (getattr(self.state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        if selected_ids and mode in {
            AnnotateMode.ADD_NEW,
            AnnotateMode.EDIT_SELECTED,
        }:
            # Saving leaves the instance selected but not in an edit mode,
            # whether the save completed an add or an edit. The selected
            # neutral state keeps Add new truthful while still letting the
            # annotator start a fresh edit by choosing Brush / Erase / Fit
            # points.
            instance_id = int(selected_ids[0])
            if mode is not AnnotateMode.NEUTRAL:
                self.annotate_workflow_controller.exit_to_neutral(reason)
            self._mask_coordinator.refresh_tool_palette_enablement()
            self._edit_session_coord.refresh_panel_selection_state()
            self._render_neutral_tool_palette()
            layer = self._target_router.target_layer_for(self.state.active_annotate_target)
            if layer is not None:
                set_selected_label(layer, instance_id)
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return
        self._exit_annotate_workflow_to_neutral(reason)

    def _enter_drag_points_if_fit_points_stored(self) -> None:
        """Refine an existing boundary instead of starting a fresh one.

        When the Fit points tool is activated on a selected nucleus that
        already carries stored boundary points, re-enter Drag-points
        sub-mode on those points so the annotator refines the existing
        contour. A nucleus with no stored points (e.g. brush-drawn) opens
        a blank Add-points contour as usual.
        """
        if self.state.active_annotate_target != "nucleus":
            return
        selected_ids = tuple(
            int(value)
            for value in (getattr(self.state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        if len(selected_ids) != 1:
            return
        if self.state.fit_points_for("nucleus", selected_ids[0]) is None:
            return
        self.closed_contour_section.request_drag_points_mode()

    def _register_palette_owners(self) -> None:
        from ciliascope_napari.shared.interaction.canvas_owners import (
            CiliumTraceOwner,
            ClosedContourOwner,
            InstanceEditOwner,
            LivewireOutlineOwner,
            SmartAddOwner,
        )

        self._tool_owners["Click-add"] = SmartAddOwner(
            coordinator=self._smart_add_coordinator,
            pane=self._tool_panes["Click-add"],
        )
        self._tool_owners["Outline"] = LivewireOutlineOwner(
            coordinator=self._livewire_tool,
            pane=self._tool_panes["Outline"],
        )
        self._tool_owners["Closed contour"] = ClosedContourOwner(
            section=self.closed_contour_section,
        )
        self._tool_owners["Trace mask"] = CiliumTraceOwner(
            section=self.cilium_trace_section,
            edit_session_active=lambda: self._edit_session_coord.session.is_active,
        )
        ie_owner = InstanceEditOwner(
            section=self.instance_edit_section,
            pane_by_role={
                "merge": self._tool_panes["Merge"],
                "split": self._tool_panes["Split"],
            },
        )
        self._tool_owners["Merge"] = ie_owner
        self._tool_owners["Split"] = ie_owner

    def _on_tool_requested(self, name: str) -> None:
        """Activate a palette tool for the current Annotate mode."""
        from ciliascope_napari.shared.interaction.controller import OwnershipContext

        if self.annotate_workflow_controller.current_mode is AnnotateMode.NEUTRAL:
            self._on_neutral_tool_requested(name)
            return

        allowed = {handler.name for handler in self.tool_palette.handlers}
        if name not in allowed:
            return
        if name != "Click-add" and self._target_router.active_tool_is("Click-add"):
            self._smart_add_coordinator.deactivate_smart_add()

        # Brush, Erase, and Fill are mode toggles on the active session
        # layer. They do not register canvas ownership through
        # _tool_owners; the session already owns the layer through
        # EditSessionOwner. Gate on session-active before recording the
        # tool so a rejected click does not leave the workflow
        # controller's current_tool out of sync with what visibly
        # happened.
        if name in {"Brush", "Erase", "Fill"}:
            if (
                not self._edit_session_coord.session.is_active
                and not self._edit_session_coord.object_edit_is_active
            ):
                if (
                    self.annotate_workflow_controller.current_mode is AnnotateMode.EDIT_SELECTED
                    and len(tuple(getattr(self.state, "selected_ids", ()) or ())) == 1
                ):
                    self._enter_annotate_edit_selected()
                if (
                    not self._edit_session_coord.session.is_active
                    and not self._edit_session_coord.object_edit_is_active
                ):
                    return
            if self.interaction_controller.current_owner_id in {
                "closed_contour",
                "cilium_trace",
            }:
                success = self.interaction_controller.request_ownership(
                    self._edit_session_owner,
                    OwnershipContext(),
                )
                if not success:
                    return
            if self.annotate_workflow_controller.current_mode is AnnotateMode.ADD_NEW:
                self.annotate_workflow_controller.set_tool(name)
            if name == "Brush":
                self._edit_session_coord.activate_brush()
            elif name == "Erase":
                self._edit_session_coord.activate_erase()
            else:
                self._edit_session_coord.activate_fill()
            # Re-evaluate predicates so any tile whose enablement
            # depends on the new layer mode or selection reads fresh
            # state. Without this, switching tiles can leave stale
            # enabled / disabled marks between clicks.
            self.tool_palette.refresh_enablement()
            self.tool_palette.render(active_tool_name=name)
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return

        if (
            name == "Click-add"
            and self.annotate_workflow_controller.current_mode is AnnotateMode.ADD_NEW
            and self._edit_session_coord.session.is_active
        ):
            if self.interaction_controller.current_owner_id in {
                "closed_contour",
                "cilium_trace",
            }:
                success = self.interaction_controller.request_ownership(
                    self._edit_session_owner,
                    OwnershipContext(),
                )
                if not success:
                    return
            self.annotate_workflow_controller.set_tool(name)
            pane = self._tool_panes.get("Click-add")
            if pane is not None:
                self._smart_add_coordinator.activate_smart_add(pane)
            self.tool_palette.refresh_enablement()
            self.tool_palette.render(active_tool_name=name)
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return

        if self.annotate_workflow_controller.current_mode is AnnotateMode.ADD_NEW:
            self.annotate_workflow_controller.set_tool(name)
        elif self.annotate_workflow_controller.current_mode is AnnotateMode.EDIT_SELECTED:
            if name in {"Merge", "Split", "Delete"} and self.interaction_controller.is_owner(
                "edit_session"
            ):
                self.interaction_controller.force_cancel("selection command requested")
            elif (
                name in {"Merge", "Split", "Delete"}
                and (
                    self._edit_session_coord.session.is_active
                    or self._edit_session_coord.object_edit_is_active
                )
                and self.interaction_controller.current_owner_id
                in {"closed_contour", "cilium_trace"}
            ):
                self.interaction_controller.force_cancel("selection command requested")
                self._edit_session_coord.cancel_if_active()

        if name == "Delete":
            if not self.interaction_controller.is_owner("annotate_selection"):
                self.interaction_controller.force_cancel("delete command")
            self.instance_edit_section.delete_selected()
            self.tool_palette.render(active_tool_name=None)
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return

        # A geometry edit tool activated while an instance is selected but
        # no session is live (the state the workflow lands in right after
        # saving an add) must start the edit session so its Save / Discard
        # appear. The Brush / Erase / Fill tiles above already do this;
        # without the same guard a fit places points with no Save exposed.
        if (
            name in {"Closed contour", "Trace mask"}
            and self.annotate_workflow_controller.current_mode is AnnotateMode.EDIT_SELECTED
            and not self._edit_session_coord.session.is_active
            and not self._edit_session_coord.object_edit_is_active
            and len(tuple(getattr(self.state, "selected_ids", ()) or ())) == 1
        ):
            self._enter_annotate_edit_selected()
            if (
                not self._edit_session_coord.session.is_active
                and not self._edit_session_coord.object_edit_is_active
            ):
                return

        owner = self._tool_owners.get(name)

        if owner is not None:
            if name == "Closed contour":
                self._configure_closed_contour_replacement_for_current_edit()
            if name == "Outline":
                self._configure_outline_replacement_for_current_edit()
            selected_ids_before_tool = tuple(getattr(self.state, "selected_ids", ()) or ())
            role_changed = False
            role = None
            if hasattr(owner, "set_pending_role"):
                role_map = {"Merge": "merge", "Split": "split"}
                role = role_map.get(name)
                if role is not None:
                    role_changed = owner._pending_role != role
                    owner.set_pending_role(role)
            is_current = owner is self.interaction_controller.current_owner
            if is_current and not role_changed:
                return
            ctx = OwnershipContext(target=self.state.active_annotate_target)
            if is_current and role_changed:
                owner.cancel()
                owner.set_pending_role(role)
                success = owner.begin(ctx)
            else:
                success = self.interaction_controller.request_ownership(owner, ctx)
            if success and name == "Closed contour":
                self._enter_drag_points_if_fit_points_stored()
            if success and role in {"merge", "split"} and selected_ids_before_tool:
                target = self.state.selection.active_annotate_target
                if target in {"cilium", "nucleus"}:
                    seed_yx_by_id = {
                        int(instance_id): seed_yx
                        for instance_id in selected_ids_before_tool
                        if (seed_yx := self.state.selection.seed_for(target, int(instance_id)))
                        is not None
                    }
                    self.state.selection.replace_selection(
                        target,
                        selected_ids_before_tool,
                        seed_yx_by_id=seed_yx_by_id,
                        active_instance_id=int(selected_ids_before_tool[-1]),
                    )
                self.instance_edit_section.refresh_controls()
                self.selection_overlay.refresh()
                self.tool_palette.refresh_enablement()
            self.tool_palette.render(active_tool_name=name if success else None)
        else:
            if not self.interaction_controller.is_owner("annotate_selection"):
                self.interaction_controller.force_cancel("tool switch")
            idx = self._tool_index_for_name(name)
            if idx is not None:
                self._target_router.on_tool_activated(idx)
            self.tool_palette.render(active_tool_name=name)
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _on_neutral_tool_requested(self, name: str) -> None:
        """Activate the visible single-selection palette from neutral state.

        The single-selected palette tiles (Brush, Erase, Closed contour)
        implicitly enter EDIT_SELECTED. Merge / Delete /
        Wrap merge are surfaced on the multi-instance actions panel,
        not the palette, so they never route through here.
        """
        selected_ids = tuple(getattr(self.state, "selected_ids", ()) or ())
        allowed = {handler.name for handler in self.tool_palette.handlers}
        if not selected_ids or len(selected_ids) != 1 or name not in allowed:
            return
        self._enter_annotate_edit_selected()
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.EDIT_SELECTED:
            return
        self._on_tool_requested(name)

    def _enter_annotate_add_new(self) -> None:
        target = self.state.active_annotate_target
        blocker = add_new_blocker(self.state, self._target_router.target_layer_for)
        if blocker is not None:
            # The same predicate disables the Add-new button, so this is
            # reached from the keybinding or a programmatic call. Show the
            # blocker, which is also the button's tooltip, so a refused
            # request explains itself instead of doing nothing.
            self.set_transient_status(blocker)
            self._edit_session_coord.refresh_panel_selection_state()
            self._target_router.refresh_annotate_target_hint()
            return
        self.closed_contour_section.set_replacement_instance(None)
        self.livewire_section.set_correct_mode(None)
        self.annotate_workflow_controller.enter_add_new()
        self.tool_palette.set_handlers(self._add_tool_handlers_by_target.get(target, ()))
        self.tool_palette.show()
        self._edit_session_coord.begin_add_new()
        if not self._edit_session_coord.session.is_active:
            # begin_add_new reports a session-start failure but leaves the
            # mode set. Return to NEUTRAL so the controller never rests in
            # ADD_NEW without a session, which would make the next Add-new
            # click do nothing.
            self.annotate_workflow_controller.exit_to_neutral("aborted")
            self.tool_palette.hide()
            self._edit_session_coord.refresh_panel_selection_state()
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return
        # Brush / Erase / Fill enablement depends on session.is_active, so
        # it is refreshed only once the session exists.
        self._mask_coordinator.refresh_tool_palette_enablement()
        # Add new offers Draw outline (Brush) or Fit to points (Closed
        # contour) without picking one: a sticky tool the workflow
        # controller recorded earlier is honoured, otherwise no tile is
        # active and the annotator's first click is the choice.
        current_tool = self.annotate_workflow_controller.current_tool
        handler_names = {handler.name for handler in self.tool_palette.handlers}
        if current_tool in handler_names:
            self._on_tool_requested(current_tool)
        else:
            self.tool_palette.render(active_tool_name=None)
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _channel_color_overlay_refresh_allowed(self) -> bool:
        coord = self._edit_session_coord
        return coord is None or not coord.session.is_active

    def _refresh_link_overlay_after_channel_color_change(self) -> None:
        if self._channel_color_overlay_refresh_allowed():
            self.linking_section._refresh_id_overlay()

    def _refresh_basal_overlay_after_channel_color_change(self) -> None:
        if self._channel_color_overlay_refresh_allowed():
            self.basal_body_section._refresh_id_overlay()

    def _refresh_basal_points_after_channel_color_change(self) -> None:
        if self._channel_color_overlay_refresh_allowed():
            self.basal_body_section._refresh_points_layer()

    def _repin_active_edit_session_after_channel_colormap_change(self) -> None:
        coord = self._edit_session_coord
        if coord is not None:
            coord.repin_active_session_layer()

    def active_add_session_for(self, target: str) -> tuple[Any, int] | None:
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.ADD_NEW:
            return None
        if target != self.state.active_annotate_target:
            return None
        session = self._edit_session_coord.session
        if not session.is_active or session.layer is None:
            return None
        instance_id = session.instance_id
        if instance_id is None:
            return None
        return (session.layer, int(instance_id))

    def show_pending_add_candidate(self, target: str, instance_id: int) -> None:
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.ADD_NEW:
            return
        prefix = "nucleus " if target == "nucleus" else "cilium "
        self.tool_palette.set_handlers(self._edit_selected_handlers_for_target(target))
        self._mask_coordinator.refresh_tool_palette_enablement()
        self.tool_palette.show()
        self.tool_palette.refresh_enablement()
        self.tool_palette.render(active_tool_name=None)
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()
        self._edit_session_coord.panel.show_session(
            header=f"New {prefix}{int(instance_id)} (not saved)",
            session_active=self._edit_session_coord.session.is_active,
        )

    def _editable_nucleus_layer_for_geometry_tool(self) -> Any | None:
        if (
            self.annotate_workflow_controller.current_mode is not AnnotateMode.EDIT_SELECTED
            or self.state.active_annotate_target != "nucleus"
        ):
            return None
        return self._edit_session_coord.editable_layer_for("nucleus")

    def _editable_nucleus_instance_id_for_geometry_tool(self) -> int | None:
        if (
            self.annotate_workflow_controller.current_mode is not AnnotateMode.EDIT_SELECTED
            or self.state.active_annotate_target != "nucleus"
        ):
            return None
        return self._edit_session_coord.editable_instance_id_for("nucleus")

    def _enter_annotate_edit_selected(self) -> None:
        target = self.state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            return
        if (
            self.annotate_workflow_controller.current_mode is AnnotateMode.EDIT_SELECTED
            and not self._edit_session_coord.session.is_active
            and not self._edit_session_coord.object_edit_is_active
        ):
            self.annotate_workflow_controller.exit_to_neutral("done")
        if target == "nucleus" and active_nucleus_projection_is_read_only(self.state):
            if not self.nucleus_object_editor.can_edit_active_object():
                self.set_transient_status(SELECT_NUCLEUS_OBJECT_REASON)
                self.nucleus_object_editor.refresh_panel()
                self._edit_session_coord.refresh_panel_selection_state()
                self._target_router.refresh_annotate_target_hint()
                return
            instance_id = int(self.state.active_nucleus_object_id)
            self.annotate_workflow_controller.enter_edit_selected(instance_id)
            self._render_edit_selected_tool_palette()
            # can_edit_active_object() above is the precondition for the
            # object edit to start, so no unwind is needed on this branch.
            self._edit_session_coord.begin_edit_selected()
            self.tool_palette.refresh_enablement()
            self.tool_palette.render(active_tool_name=None)
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return
        if self._target_router.target_layer_for(target) is None:
            return
        selected_ids = tuple(getattr(self.state, "selected_ids", ()) or ())
        if len(selected_ids) != 1:
            return
        instance_id = selected_ids[0]
        self.annotate_workflow_controller.enter_edit_selected(instance_id)
        self._render_edit_selected_tool_palette()
        self._edit_session_coord.begin_edit_selected()
        if (
            not self._edit_session_coord.session.is_active
            and not self._edit_session_coord.object_edit_is_active
        ):
            # begin_edit_selected refuses a multi-component instance before a
            # session starts. Unwind the mode so the controller never rests
            # in EDIT_SELECTED without a session.
            self.annotate_workflow_controller.exit_to_neutral("aborted")
            self.tool_palette.hide()
            self._edit_session_coord.refresh_panel_selection_state()
            self._target_router.refresh_palette_action_state()
            self._target_router.refresh_annotate_target_hint()
            return
        # The palette was rendered before the session started; Brush /
        # Erase / Fill enablement depends on session.is_active.
        self.tool_palette.refresh_enablement()
        # Edit selected enters neutral pan_zoom with no palette tile
        # active. The annotator picks Brush, Erase, or Fill explicitly.
        self.tool_palette.render(active_tool_name=None)
        # Push the now-active session into the palette footer and
        # refresh the hint so the user no longer sees the
        # click-to-select prompt over a live session.
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _parent_links_handle(self, kind: str, instance_id: int) -> str | None:
        """The handle Parent links paints for an object, while Parent links is open."""

        if not self._sub_section_is_active("links"):
            return None
        return self.linking_section._review_handle_text(kind, int(instance_id))

    def _refresh_annotate_entry_panel(self) -> None:
        mode = self.annotate_workflow_controller.current_mode
        # The selection summary and the multi-instance actions panel
        # are part of EDIT-SELECTED as well as IDLE; only ADD_NEW
        # hides them. The `is_neutral` flag on these panels means
        # "show the selection surface" rather than literal IDLE.
        selection_surface_visible = mode is not AnnotateMode.ADD_NEW
        session_active = (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        )
        self.selection_panel.set_handle_provider(self._parent_links_handle)
        self.selection_panel.refresh(
            is_neutral=selection_surface_visible,
            clear_enabled=not session_active,
        )
        self.multi_instance_actions_panel.refresh(is_neutral=selection_surface_visible)
        if mode is AnnotateMode.NEUTRAL:
            self._edit_session_coord.refresh_panel_selection_state()
            self._render_neutral_tool_palette()
            return
        if mode is AnnotateMode.ADD_NEW:
            if not self._edit_session_coord.session.is_active:
                if not self.interaction_controller.is_owner("annotate_selection"):
                    self._edit_session_coord.panel.show_idle(
                        has_selection=False,
                        has_target=False,
                        target=self.state.active_annotate_target,
                    )
                else:
                    self._edit_session_coord.refresh_panel_selection_state()
                return
            self.tool_palette.show()
            target = self.state.active_annotate_target
            target_label = "nucleus" if target == "nucleus" else "cilium"
            selected_ids = tuple(getattr(self.state, "selected_ids", ()) or ())
            session_id = self._edit_session_coord.session.instance_id
            if (
                target in {"cilium", "nucleus"}
                and session_id is not None
                and selected_ids == (int(session_id),)
            ):
                prefix = "nucleus " if target == "nucleus" else "cilium "
                # A click-added object awaiting Save or Discard keeps the
                # header it was first given, which says it is not saved.
                pending = (
                    self._smart_add_coordinator.pending_add_candidate_id(target)
                    == int(session_id)
                )
                self._edit_session_coord.panel.show_session(
                    header=(
                        f"New {prefix}{int(session_id)} (not saved)"
                        if pending
                        else f"Adding {prefix}{int(session_id)}"
                    ),
                    session_active=True,
                )
                current_names = tuple(handler.name for handler in self.tool_palette.handlers)
                handlers = self._edit_selected_handlers_for_target(target)
                next_names = tuple(handler.name for handler in handlers)
                if current_names != next_names:
                    self.tool_palette.set_handlers(handlers)
                    self.tool_palette.refresh_enablement()
                    self.tool_palette.render(active_tool_name=None)
                return
            self._edit_session_coord.panel.show_add_new(
                header=(
                    f"Adding {target_label} {int(session_id)}"
                    if session_id is not None
                    else f"Adding a new {target_label}"
                ),
                session_active=True,
            )
            return
        if mode is AnnotateMode.EDIT_SELECTED:
            if (
                not self._edit_session_coord.session.is_active
                and not self._edit_session_coord.object_edit_is_active
                and not self.interaction_controller.is_owner("annotate_selection")
            ):
                self._edit_session_coord.panel.show_idle(
                    has_selection=False,
                    has_target=False,
                    target=self.state.active_annotate_target,
                )
                return
            self._render_edit_selected_tool_palette()

    def _exit_annotate_workflow_to_neutral(self, reason: str) -> None:
        if self.annotate_workflow_controller.current_mode is AnnotateMode.NEUTRAL:
            return
        prior_mode = self.annotate_workflow_controller.current_mode
        self.closed_contour_section.set_replacement_instance(None)
        self.livewire_section.set_correct_mode(None)
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            self._edit_session_coord.cancel_if_active()
        if prior_mode is AnnotateMode.ADD_NEW:
            self.state.selection.clear_selection(clear_target=False)
            self._smart_add_coordinator.clear_pending_add_candidate()
        self.annotate_workflow_controller.exit_to_neutral(reason)
        if not self.interaction_controller.is_owner("annotate_selection"):
            self.interaction_controller.force_cancel(reason)
        target = self.state.active_annotate_target
        if target in {"cilium", "nucleus"}:
            self.tool_palette.set_handlers(self._target_tool_handlers.get(target, ()))
        self._mask_coordinator.refresh_tool_palette_enablement()
        self.tool_palette.render(active_tool_name=None)
        self._edit_session_coord.refresh_panel_selection_state()
        self._render_neutral_tool_palette()
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _render_neutral_tool_palette(self) -> None:
        is_neutral = self.annotate_workflow_controller.current_mode is AnnotateMode.NEUTRAL
        self.selection_panel.refresh(is_neutral=is_neutral)
        target = self.state.active_annotate_target
        selected_ids = tuple(
            int(value)
            for value in (getattr(self.state, "selected_ids", ()) or ())
            if int(value) > 0
        )
        if target not in {"cilium", "nucleus"} or not selected_ids:
            self.tool_palette.hide()
            self.tool_palette.render(active_tool_name=None)
            return
        if len(selected_ids) == 1:
            handlers = self._edit_selected_handlers_for_target(target)
        else:
            handlers = self._multi_selected_handlers_for_target(target)
        current_names = tuple(handler.name for handler in self.tool_palette.handlers)
        next_names = tuple(handler.name for handler in handlers)
        if current_names != next_names:
            self.tool_palette.set_handlers(handlers)
        if not handlers:
            self.tool_palette.hide()
            self.tool_palette.render(active_tool_name=None)
            return
        self.tool_palette.show()
        self.tool_palette.refresh_enablement()
        self.tool_palette.render(active_tool_name=None)

    def _multi_selected_handlers_for_target(self, target: str) -> tuple[ToolHandler, ...]:
        # Merge / Delete live on the multi-instance actions panel; the
        # palette is empty at multi-selected and the renderer hides it.
        del target
        return ()

    def _after_multi_instance_action(self) -> None:
        self.instance_edit_section.refresh_controls()
        self.selection_overlay.refresh()
        self._refresh_annotate_entry_panel()
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()

    def _merge_selected_from_multi_instance_panel(self) -> bool | None:
        accepted = self.instance_edit_section.merge_selected()
        if accepted is False:
            message = self.instance_edit_section.status_label.text()
            self.multi_instance_actions_panel.show_status(message)
        return accepted

    def _delete_selected_from_multi_instance_panel(self) -> bool:
        # Match the palette-tile Delete path: cancel any active edit
        # session and tool ownership before applying the delete so a
        # spline-fit or closed-contour session does not survive after
        # its underlying instance is gone.
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ) and self.interaction_controller.current_owner_id in {
            "closed_contour",
            "edit_session",
        }:
            self.interaction_controller.force_cancel("delete command")
            self._edit_session_coord.cancel_if_active()
        elif not self.interaction_controller.is_owner(
            "annotate_selection"
        ) and not self.interaction_controller.is_owner("instance_edit"):
            self.interaction_controller.force_cancel("delete command")
        applied = bool(self.instance_edit_section.delete_selected())
        self.tool_palette.render(active_tool_name=None)
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()
        return applied

    def _split_selected_from_multi_instance_panel(self) -> None:
        """Enter the line-split flow on the multi-instance panel.

        Split arms the shape layer that the annotator draws across
        the selected instance; the preview computes automatically as
        points accumulate. Apply / Cancel land via the panel's
        ``apply_split_button`` / ``cancel_split_button``, and Apply's
        enabled state tracks the live preview, so no separate banner is
        propagated from the section.
        """

        from ciliascope_napari.shared.interaction.controller import OwnershipContext

        owner = self._tool_owners.get("Split")
        if owner is None:
            return
        ctx = OwnershipContext(target=self.state.active_annotate_target)
        self.interaction_controller.request_role(owner, role="split", ctx=ctx)

    def _confirm_split_from_multi_instance_panel(self) -> None:
        self.instance_edit_section.confirm_split()

    def _cancel_split_from_multi_instance_panel(self) -> None:
        self.instance_edit_section.cancel_split()

    def _split_state_for_multi_instance_panel(self) -> tuple[bool, bool]:
        section = self.instance_edit_section
        return (section.is_in_split_mode, section.split_preview_ready)

    def _render_edit_selected_tool_palette(self) -> None:
        target = self.state.active_annotate_target
        selected_ids = tuple(getattr(self.state, "selected_ids", ()) or ())
        if target not in {"cilium", "nucleus"} or not selected_ids:
            self.tool_palette.hide()
            return
        active_name = None
        active_index = self.tool_palette.active_tool_index()
        if active_index is not None and active_index < len(self.tool_palette.handlers):
            active_name = self.tool_palette.handlers[active_index].name
        handlers = self._edit_selected_handlers_for_target(target)
        current_names = tuple(handler.name for handler in self.tool_palette.handlers)
        next_names = tuple(handler.name for handler in handlers)
        if current_names != next_names:
            self.tool_palette.set_handlers(handlers)
        self.tool_palette.show()
        self.tool_palette.refresh_enablement()
        self.tool_palette.render(
            active_tool_name=active_name if active_name in next_names else None
        )

    def _edit_selected_handlers_for_target(self, target: str) -> tuple[ToolHandler, ...]:
        names_by_target = {
            "cilium": {
                "Brush",
                "Erase",
            },
            "nucleus": {
                "Closed contour",
                "Brush",
                "Erase",
            },
        }
        names = names_by_target.get(target, set())
        if target == "nucleus" and active_nucleus_projection_is_read_only(self.state):
            names = {"Closed contour", "Brush", "Erase"}
        if target == "cilium":
            order = ("Brush", "Erase")
        else:
            order = ("Brush", "Erase", "Closed contour")
        return self._handlers_in_order(
            target=target,
            names=tuple(name for name in order if name in names),
            group="Edit",
        )

    def _handlers_in_order(
        self, *, target: str, names: tuple[str, ...], group: str | None = None
    ) -> tuple[ToolHandler, ...]:
        by_name = {handler.name: handler for handler in self._target_tool_handlers.get(target, ())}
        return tuple(
            (replace(by_name[name], group=group) if group is not None else by_name[name])
            for name in names
            if name in by_name
        )

    def _configure_outline_replacement_for_current_edit(self) -> None:
        instance_id = self._editable_nucleus_instance_id_for_geometry_tool()
        self.livewire_section.set_correct_mode(instance_id)

    def _configure_closed_contour_replacement_for_current_edit(self) -> None:
        if (
            self.annotate_workflow_controller.current_mode is not AnnotateMode.EDIT_SELECTED
            or self.state.active_annotate_target != "nucleus"
        ):
            self.closed_contour_section.set_replacement_instance(None)
            return
        instance_id = self._edit_session_coord.editable_instance_id_for("nucleus")
        if instance_id is None:
            self.closed_contour_section.set_replacement_instance(None)
            return
        selected_ids_after = tuple(getattr(self.state, "selected_ids", ()) or ())
        if not selected_ids_after and self.state.active_nucleus_object_id is not None:
            selected_ids_after = (int(self.state.active_nucleus_object_id),)
        self.closed_contour_section.set_replacement_instance(
            int(instance_id),
            selected_ids_after=selected_ids_after,
            selected_label_after=int(instance_id),
            layer_getter=lambda: self._edit_session_coord.editable_layer_for("nucleus"),
        )

    def _on_annotate_target_changed(self, target: str) -> None:
        if (
            self._edit_session_coord.session.is_active
            or self._edit_session_coord.object_edit_is_active
        ):
            current = self.state.active_annotate_target
            self.target_radio.render(current)
            self.set_transient_status("Save or Discard the active edit before switching targets.")
            return
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL:
            self._exit_annotate_workflow_to_neutral("target_switch")
        self._target_router.on_target_changed(target)
        self._apply_annotate_mask_visibility_filter()
        # The disconnected-pieces notice and its Split fragments act on the
        # target's mask, so they follow the target.
        self.annotate_section.refresh_disconnected_pieces_notice()

    def _on_workflow_tab_changed(self, index: int) -> None:
        if self._reverting_workflow_tab:
            self._last_workflow_tab_index = index
            return
        if (
            index != self._last_workflow_tab_index
            and self.interaction_controller.current_owner_id == "cilium_trace"
            and self.cilium_trace_section.has_transient_input()
        ):
            previous_index = self._last_workflow_tab_index
            self._reverting_workflow_tab = True
            try:
                self.workflow_tabs.setCurrentIndex(previous_index)
            finally:
                self._reverting_workflow_tab = False
            self.set_transient_status("Save or Discard active trace before switching tabs.")
            return
        if self._edit_session_coord is not None:
            if not self._edit_session_coord.auto_save_if_active(
                "switch workflow tabs"
            ):
                previous_index = self._last_workflow_tab_index
                self._reverting_workflow_tab = True
                try:
                    self.workflow_tabs.setCurrentIndex(previous_index)
                finally:
                    self._reverting_workflow_tab = False
                return
        self._last_workflow_tab_index = index
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL:
            self._exit_annotate_workflow_to_neutral("tab_switch")
        else:
            if (
                self.interaction_controller.is_owner("basal_body_review")
                and self.basal_body_section.is_place_mode_active
            ):
                self.basal_body_section.exit_place_mode(reason="tab_switch")
            self.interaction_controller.force_cancel("tab switch")
        self._target_router.on_workflow_tab_switched(index)
        self._apply_sub_section_ownership()
        self.basal_body_section.refresh_controls()
        self._last_workflow_tab_index = index
        if self._sub_section_is_active("masks"):
            self._ensure_annotate_target_selected()
        self._apply_annotate_mask_visibility_filter()
        self._refresh_annotate_entry_panel()

    def save_open_edit_before_sub_section_switch(self) -> bool:
        """Save an open mask edit before a hosted section takes the canvas.

        Opening Parent links, Basal bodies or Save for training ends the
        edit, so it is saved first, as a switch of workflow tab saves it.
        Returns ``False`` when the save is refused (the edited object is in
        pieces, or training is writing this image); the edit then stays
        open and the switch does not happen.
        """

        coord = self._edit_session_coord
        if coord is None:
            return True
        return coord.auto_save_if_active("open another section")

    def _on_sub_section_changed(self, key: str) -> None:
        """A hosted section became active inside Masks: hand it the canvas."""

        if self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL:
            self._exit_annotate_workflow_to_neutral("sub_section_switch")
        elif (
            key != "basal"
            and self.interaction_controller.is_owner("basal_body_review")
            and self.basal_body_section.is_place_mode_active
        ):
            self.basal_body_section.exit_place_mode(reason="sub_section_switch")
        self._apply_sub_section_ownership()
        self.basal_body_section.refresh_controls()
        if key == "masks":
            self._ensure_annotate_target_selected()
            # Returning to the mask tools pins the target mask as the
            # canvas-active layer again, as entering the tab does.
            self._target_router.on_workflow_tab_switched(
                self.workflow_tab_indices.get("Annotate", -1)
            )
        self._apply_annotate_mask_visibility_filter()
        self._refresh_annotate_entry_panel()

    def _apply_sub_section_ownership(self) -> None:
        links_active = self._sub_section_is_active("links")
        basal_active = self._sub_section_is_active("basal")
        self.linking_section.set_link_tab_active(links_active)
        self.basal_body_section.set_basal_tab_active(basal_active)
        if links_active and self.linking_section.is_enabled:
            from ciliascope_napari.shared.interaction.controller import OwnershipContext

            self.interaction_controller.request_ownership(
                self._link_review_owner,
                OwnershipContext(),
            )

    def _ensure_annotate_target_selected(self) -> None:
        target = self.state.active_annotate_target
        if (
            target in {"nucleus", "cilium"}
            and self._target_router.target_layer_for(target) is not None
        ):
            self.target_radio.render(target)
            return
        for candidate in ("nucleus", "cilium"):
            if self._target_router.target_layer_for(candidate) is not None:
                self.target_radio.activate(candidate)
                return
        self.target_radio.clear()

    def _annotate_tab_is_active(self) -> bool:
        """Whether the mask tools themselves are in front of the user.

        The Masks tab also hosts parent links, basal bodies, and
        save-for-training; while one of those is open the mask tools are
        not the active section, so their per-target behaviour (the
        active-mask visibility filter, the target radio) stands down.
        """

        if self.workflow_tabs is None:
            return False
        return self._sub_section_is_active("masks")

    def _mask_layers_for_visibility_filter(self) -> tuple[Any, ...]:
        layers: list[Any] = []
        for layer in (self.state.layers.mask_layer, self.state.layers.nucleus_mask_layer):
            if layer is not None and all(
                not self._same_napari_layer(layer, existing) for existing in layers
            ):
                layers.append(layer)
        return tuple(layers)

    def _target_layer_for_visibility_filter(self, target: str | None) -> Any | None:
        if target not in {"cilium", "nucleus"}:
            return None
        return self._target_router.target_layer_for(target)

    def _apply_annotate_mask_visibility_filter(self) -> None:
        checkbox = self.show_active_mask_only_checkbox
        show_active_only = bool(checkbox is not None and checkbox.isChecked())
        mask_layers = self._mask_layers_for_visibility_filter()
        active_layer = self._target_layer_for_visibility_filter(self.state.active_annotate_target)
        should_filter = (
            show_active_only and self._annotate_tab_is_active() and active_layer is not None
        )
        for layer in mask_layers:
            visible = self._same_napari_layer(layer, active_layer) if should_filter else True
            if getattr(layer, "visible", True) != visible:
                layer.visible = visible

    def _same_napari_layer(self, first: Any, second: Any) -> bool:
        return same_layer(first, second)

    def _handle_sample_loaded_interrupt(self) -> None:
        if self.annotate_workflow_controller.current_mode is not AnnotateMode.NEUTRAL:
            self._exit_annotate_workflow_to_neutral("sample_load")
            return
        self.interaction_controller.force_cancel("sample load")

    def _tool_index_for_name(self, name: str) -> int | None:
        for i, handler in enumerate(self.tool_palette.handlers):
            if handler.name == name:
                return i
        return None

    def _on_target_requested(self, target_id: str) -> None:
        """Render radio from controller truth when user clicks a target."""
        self.target_radio.render(target_id)

    def _on_link_review_toggled(self, checked: bool) -> None:
        from ciliascope_napari.shared.interaction.controller import OwnershipContext

        if checked and self.linking_section.is_enabled:
            self.interaction_controller.request_ownership(
                self._link_review_owner, OwnershipContext()
            )
        elif not checked and self.interaction_controller.is_owner("link_review"):
            self.interaction_controller.force_cancel("link review disabled")

    def _on_basal_placement_mode_changed(self, _old, new, reason: str) -> None:
        from ciliascope_napari.shared.interaction.controller import OwnershipContext

        if getattr(new, "value", None) != "off":
            self.interaction_controller.request_ownership(
                self._basal_body_review_owner, OwnershipContext()
            )
            return
        if self.interaction_controller.is_owner("basal_body_review"):
            self.interaction_controller.force_cancel(f"basal body place mode exited: {reason}")

    def _on_ownership_changed(self, prev_id: str, new_id: str) -> None:
        """Render palette and radio to reflect the new canvas owner."""
        if new_id == "annotate_selection":
            self.tool_palette.render(active_tool_name=None)
            target = self.state.active_annotate_target
            self.target_radio.render(target)
        self._target_router.refresh_palette_action_state()

    def _on_instance_edit_applied(self) -> None:
        """Return one-shot merge/split commands to selection after apply."""
        self.selection_overlay.refresh()
        if self.interaction_controller.is_owner("instance_edit"):
            self.interaction_controller.force_cancel("instance edit applied")
        if self.annotate_workflow_controller.current_mode is AnnotateMode.EDIT_SELECTED:
            self._exit_annotate_workflow_to_neutral("done")

    def _on_split_state_changed(self) -> None:
        """Re-render the multi-instance panel when the section's
        in-flight line-split state advances (entered, preview ready,
        saved, cancelled, or evicted by Delete)."""

        mode = self.annotate_workflow_controller.current_mode
        self.multi_instance_actions_panel.refresh(is_neutral=mode is not AnnotateMode.ADD_NEW)

    def _closed_contour_targets_object_temporary_layer(self) -> bool:
        return bool(
            self.state.active_annotate_target == "nucleus"
            and self._edit_session_coord.object_edit_is_active
        )

    def _on_closed_contour_edit_recorded(self) -> None:
        if self._closed_contour_targets_object_temporary_layer():
            return
        self._workspace_undo_coord.record_edit("closed_contour")

    def _on_closed_contour_applied(self) -> None:
        if self._closed_contour_targets_object_temporary_layer():
            self._mask_coordinator.refresh_tool_palette_enablement()
            self._target_router.refresh_palette_action_state()
            return
        self._lifecycle.on_instance_edit_applied()

    def _on_nucleus_object_selection_changed(self) -> None:
        self.selection_overlay.refresh()
        if self._edit_session_coord is not None:
            self._refresh_annotate_entry_panel()
        self._target_router.refresh_annotate_target_hint()
        self._target_router.refresh_palette_action_state()
        self._mask_coordinator.refresh_tool_palette_enablement()

    def _refresh_link_selection_state(self) -> None:
        target = self._target_router.infer_selection_target()
        if target in {"cilium", "nucleus"}:
            if self.interaction_controller.is_owner("annotate_selection"):
                self._target_router.arm_selection_target(target)
        # Picking an object for link or basal-body review leaves no mask
        # target picked; the Nucleus / Cilium buttons show that, so a
        # highlighted target never sits beside an Add new that waits for one.
        self.target_radio.render(self.state.active_annotate_target)
        self.selection_overlay.refresh()
        self.instance_edit_section.refresh_controls()
        self._mask_coordinator.refresh_tool_palette_enablement()
        self._target_router.refresh_palette_action_state()
        self._target_router.refresh_annotate_target_hint()
        # The heading above the mask tools names the selection too; a cilium
        # picked from the Parent links list is the selection it names.
        self._refresh_annotate_entry_panel()
