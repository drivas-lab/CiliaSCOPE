"""Coordinates the EditSession with widget infrastructure.

Bridges the pure-Python EditSession state machine with the Qt panel,
spatial guard, fill tool, and mask coordination layer.
The widget composition root creates one instance and connects signals.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from qtpy.QtCore import QTimer

from ciliascope.instance_edit import (
    apply_nucleus_brush_fill,
    default_brush_size_px,
    default_brush_size_um,
    stroke_size_px,
    wrap_merge_multicomponent_nucleus,
)
from ciliascope.instance_edit.envelope_guard import edit_envelope_margin_px
from ciliascope.instance_edit.normalize import count_connected_components, split_multicomponent_ids
from ciliascope.instance_edit.piece_sentences import (
    cleared_records_sentence,
    equally_near_pieces_sentence,
    relinked_parents_sentence,
    separate_labels_sentence,
)
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope.state.session_signals import SessionSignals
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.editing_tools.fill import fill_all_interior_holes, fill_at_point
from ciliascope_napari.shared.interaction.keybinding_handle import KeybindingHandle
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope_napari.shared.overlays.object_projection_ui import (
    active_nucleus_projection_is_read_only,
)
from ciliascope_napari.shared.status.slot_recovery import recover_slot_error
from ciliascope_napari.surfaces.annotate.edit_session.add_new_gate import add_new_blocker
from ciliascope_napari.surfaces.annotate.edit_session.edit_context_bar import EditContextBar
from ciliascope_napari.surfaces.annotate.edit_session.session import EditMode, EditSession
from ciliascope_napari.surfaces.annotate.edit_session.spatial_guard import SpatialProximityGuard
from ciliascope_napari.surfaces.annotate.edit_session.subtool_activator import SubtoolActivator
from ciliascope_napari.surfaces.annotate.instance_ops.nucleus_object_editor import (
    SELECT_NUCLEUS_OBJECT_REASON,
)

_TRAINING_WRITE_REFUSAL = "Training is using this image. Save after it finishes."


class EditSessionCoordinator:
    """Wires EditSession lifecycle into the napari plugin widget.

    Created by the widget composition root after all sections exist.
    Owns the EditSessionPanel and EditSession instances and connects
    their signals to the mask coordination layer.
    """

    def __init__(
        self,
        *,
        state: Any,
        viewer: Any,
        selection_overlay: Any,
        workspace_history: Any,
        mask_coordinator: Any,
        target_router: Any,
        brush_recorder: Any,
        get_suppress_count: Any,
        set_suppress_count: Any,
        set_status: Any,
        theme_broker: Any,
        brush_options_pane: Any,
        set_status_source: Any | None = None,
        train_tab: Any | None = None,
        nucleus_object_editor: Any | None = None,
        nucleus_object_overlay: Any | None = None,
        cilium_overlap_overlay: Any | None = None,
        connect_entry_signals: bool = True,
        mark_annotation_mutated: Callable[[], None] | None = None,
        notify_done_succeeded: Callable[[], None] | None = None,
        prepare_session_save: Callable[[], bool] | None = None,
        only_a_proposal_is_pending: Callable[[], bool] | None = None,
        leave_session_tool: Callable[[], None] | None = None,
        preference_signals: SessionSignals | None = None,
        load_preferences: Callable[[], UserPreferences],
        update_preferences: Callable[..., UserPreferences],
        show_masks_note: Callable[[str, frozenset[int], str], None] | None = None,
    ) -> None:
        self._state = state
        # Where Split fragments says what it did to reviewed records: the
        # Masks tab note, which stays until acknowledged. It is given the
        # sentence, the split labels and their target ("cilium" or
        # "nucleus"). Without it the footer says it, and the save that
        # follows replaces that line.
        self._show_masks_note = show_masks_note
        # True while Save commits a split made by the Split fragments
        # action of the save gate; see ``_on_save_gate_split``.
        self._saving_a_split = False
        self._viewer = viewer
        self._mask_coordinator = mask_coordinator
        self._target_router = target_router
        self._workspace_history = workspace_history
        self._set_status = set_status
        self._set_status_source = set_status_source or (
            lambda _source, _message: None
        )
        self._brush_options_pane = brush_options_pane
        self._train_tab = train_tab
        self._nucleus_object_editor = nucleus_object_editor
        self._nucleus_object_overlay = nucleus_object_overlay
        self._cilium_overlap_overlay = cilium_overlap_overlay
        self._mark_annotation_mutated = mark_annotation_mutated
        self._prepare_session_save = prepare_session_save
        self._only_a_proposal_is_pending = only_a_proposal_is_pending
        self._leave_session_tool = leave_session_tool
        self._preference_signals = preference_signals
        self._load_preferences = load_preferences
        self._update_preferences = update_preferences
        # The coordinator runs save and the panel/footer teardown in
        # ``_on_done`` but does not know about widget-level annotate
        # workflow state. The widget registers a callback here; the
        # coordinator fires it ONLY when the done request resulted in a
        # successful save. A refused save (disconnected object mask,
        # failed connectivity check) leaves the session active so the
        # annotator can repair the mask, and the widget callback never
        # fires, which is what prevents the exit-to-neutral path from
        # silently tearing the session down.
        self._notify_done_succeeded = notify_done_succeeded

        self.edit_context_bar = EditContextBar(
            state=state,
            theme_broker=theme_broker,
            set_connectivity_status=(
                lambda message: self._set_status_source(
                    "connectivity_refusal",
                    message,
                )
            ),
        )
        # The tool palette's Stop-tool button is suppressed for the
        # duration of an Edit session so Save / Discard in the session
        # footer are the only visible exits. The composition root
        # registers the palette via ``attach_tool_palette`` once the
        # palette exists; until then the suppression hook is a no-op.
        self._tool_palette: Any | None = None
        self._multi_instance_panel: Any | None = None

        # Passive overlap capture for the session draw path. EditSession
        # suppresses the free-paint mask handlers, so the session itself folds
        # same-target collisions into the per-object masks on save.
        self._overlap_controllers = {
            "nucleus": ObjectOverlapController(nucleus_target_spec()),
            "cilium": ObjectOverlapController(cilium_target_spec()),
        }
        self._nucleus_overlap_controller = self._overlap_controllers["nucleus"]

        self._session = EditSession(
            state=state,
            selection_overlay=selection_overlay,
            workspace_history=workspace_history,
            get_suppress_count=get_suppress_count,
            set_suppress_count=set_suppress_count,
            on_session_saved=self._on_session_saved,
            set_status=set_status,
            disable_click_to_select=target_router.uninstall_click_to_select_callbacks,
            enable_click_to_select=target_router.install_click_to_select_callbacks,
            capture_overlap_on_save=self._capture_overlap_on_save,
        )

        self._spatial_guard: SpatialProximityGuard | None = None
        self._esc_handle: KeybindingHandle | None = None
        self._controller: Any | None = None
        self._edit_session_owner: Any | None = None
        self._on_session_ended: Callable[[], None] | None = None
        self._stroke_fill_layer: Any | None = None
        # Edit-session subtool is rendered truth for the palette and
        # the invariant for the canvas owner. ``Brush``/``Erase``/``Fill``
        # name the subtool the user has chosen; ``Adjust selected`` names
        # the default handle-adjustment mode and renders no palette
        # tile. ``expected_layer_mode`` mirrors the napari layer mode the
        # subtool requires so the InteractionController can re-pin if a
        # stray write swaps modes.
        self._subtool_activator = SubtoolActivator(
            session=self._session,
            viewer=self._viewer,
            nucleus_object_editor=self._nucleus_object_editor,
            object_edit_is_active=lambda: self.object_edit_is_active,
            pin_session_layer=self._pin_session_layer,
            set_status=self._set_status,
            do_fill_at_cursor=self.do_fill_at_cursor,
        )

        self._connect_panel_signals(connect_entry_signals=connect_entry_signals)

    @property
    def panel(self) -> EditContextBar:
        """The edit-context bar, addressed as the add-entry / session panel.

        One widget carries the add-entry controls, the selection summary,
        and the save/discard footer; this alias lets the coordinator's
        add-entry and session-header call sites name it as the panel.
        """
        return self.edit_context_bar

    @property
    def session_footer(self) -> EditContextBar:
        """The edit-context bar, addressed as the save/discard footer.

        Same object as :attr:`panel`; the bar hosts the Save / Discard
        controls and the save-refusal banner in its session state.
        """
        return self.edit_context_bar

    def attach_tool_palette(self, tool_palette: Any) -> None:
        """Register the Masks tool palette for session-driven
        Stop-tool button suppression.

        The composition root calls this once after the palette and the
        coordinator both exist. While the session footer is visible the
        palette's Stop-tool footer button is hidden so the user has
        only one unambiguous exit pair (Save / Discard); when the footer
        hides, the palette's own visibility logic is restored.
        """
        self._tool_palette = tool_palette

    def attach_multi_instance_actions_panel(self, panel: Any) -> None:
        """Register the multi-instance Split / Delete panel for
        session-driven suppression.

        The composition root calls this once after the panel and the
        coordinator both exist. While a session is active the panel is
        hidden so the bar's Save / Discard is the only standing action
        pair; when the session ends the panel's own selection-driven
        visibility is restored.
        """
        self._multi_instance_panel = panel

    def _set_session_footer_visible(self, visible: bool) -> None:
        """Single chokepoint for session-active palette suppression.

        The edit-context bar shows its Save / Discard controls from its own
        session state (driven by ``show_session`` / ``show_idle``), so this
        helper only keeps the palette's Stop-tool suppression symmetric with
        the session, whichever lifecycle path (save, cancel, auto-save, idle
        refresh) ended it.
        """
        if self._tool_palette is not None:
            self._tool_palette.set_session_active(bool(visible))
        if self._multi_instance_panel is not None:
            self._multi_instance_panel.set_session_active(bool(visible))

    def attach_interaction_controller(
        self, controller: Any, edit_session_owner: Any
    ) -> None:
        """Hand the coordinator the canvas-ownership controller and the
        session's canvas owner so it can request and release ownership
        as sessions start and end. The composition root calls this once
        after both the controller and the owner exist.
        """
        self._controller = controller
        self._edit_session_owner = edit_session_owner

    def begin_add_new(self) -> None:
        """Start an Add new edit session on the active target. The
        widget calls this when entering Add new through the palette
        path; the panel's add_new_requested signal routes through the
        same internal slot.
        """
        self._on_add_new()

    def begin_edit_selected(self) -> None:
        """Start a scoped edit session on the active target's selected
        instance. The widget calls this when a one-instance edit tool is
        activated from the selection-driven palette.
        """
        self._on_edit_selected()

    def set_on_session_ended(self, callback: Callable[[], None] | None) -> None:
        """Register a callback fired whenever a session ends (save /
        cancel / owner takeover / auto-save).

        The widget registers a palette clear so the active tile stops
        claiming a tool is active once the layer is no longer in a
        session-driven mode.
        """
        self._on_session_ended = callback

    @property
    def session(self) -> EditSession:
        return self._session

    @property
    def active_tool_name(self) -> str | None:
        """The current edit-session subtool name, or ``None`` when no
        subtool is selected (the session is idle or in Adjust selected).
        """
        return self._subtool_activator.active_tool_name

    @property
    def expected_layer_mode(self) -> str:
        """The napari Labels-layer mode this subtool requires."""
        return self._subtool_activator.expected_layer_mode

    @property
    def object_edit_is_active(self) -> bool:
        return bool(
            self._nucleus_object_editor is not None
            and self._nucleus_object_editor.is_editing
        )

    @property
    def object_edit_layer(self) -> Any | None:
        if not self.object_edit_is_active:
            return None
        return self._nucleus_object_editor.temporary_layer

    def editable_layer_for(self, target: str) -> Any | None:
        if target == "nucleus" and self.object_edit_is_active:
            return self.object_edit_layer
        if self._session.is_active and target == self._state.active_annotate_target:
            return self._session.layer
        return self._target_router.target_layer_for(target)

    def editable_instance_id_for(self, target: str) -> int | None:
        if target == "nucleus" and self.object_edit_is_active:
            return 1
        if self._session.is_active and target == self._state.active_annotate_target:
            instance_id = self._session.instance_id
            return int(instance_id) if instance_id is not None else None
        selected_ids = tuple(getattr(self._state, "selected_ids", ()) or ())
        return int(selected_ids[0]) if len(selected_ids) == 1 else None


    def _pin_session_layer(
        self, *, mode: str, selected_label: int | None = None
    ) -> None:
        """Pin the session layer as the active layer with the requested mode.

        Brush/Erase/Fill rely on napari routing mouse events to the
        right Labels layer; pinning here keeps that contract even when a
        sibling event (e.g. another section adding a layer) swaps the
        active layer out from under the edit session.
        """
        layer = self._session.layer
        if layer is None:
            return
        set_active_layer(self._viewer, layer)
        set_layer_mode(layer, mode)
        if selected_label is not None:
            set_selected_label(layer, selected_label)

    def repin_active_session_layer(self) -> None:
        """Restore the active edit-session layer after another surface writes layers."""
        if self.object_edit_is_active:
            layer = self.object_edit_layer
            if layer is None:
                return
            set_active_layer(self._viewer, layer)
            set_layer_mode(layer, self.expected_layer_mode)
            if self.active_tool_name == "Brush":
                set_selected_label(layer, 1)
            return
        if not self._session.is_active:
            return
        selected_label = (
            self._session.instance_id
            if self.active_tool_name == "Brush"
            else None
        )
        self._pin_session_layer(
            mode=self.expected_layer_mode,
            selected_label=selected_label,
        )

    # -- Panel signal handlers --

    def _connect_panel_signals(self, *, connect_entry_signals: bool) -> None:
        if connect_entry_signals:
            self.panel.add_new_requested.connect(self._on_add_new)
        self.session_footer.done_requested.connect(self._on_done)
        self.session_footer.cancel_requested.connect(self._on_cancel)
        # Brush, Erase and Fill tiles live on the tool palette and reach this
        # coordinator through AnnotateWorkflowCoordinator._on_tool_requested.
        # The palette's brush width is authored in micrometres; a change
        # re-converts the active layer's pixel brush and persists the
        # physical width for the active target.
        self._brush_options_pane.size_um_changed.connect(
            self._on_brush_size_um_changed
        )
        if self._preference_signals is not None:
            self._preference_signals.brush_size_um_changed.connect(
                self._on_persisted_brush_size_changed
            )

    def _request_canvas_ownership(self) -> None:
        if self._controller is not None and self._edit_session_owner is not None:
            from ciliascope_napari.shared.interaction.controller import OwnershipContext

            self._controller.request_ownership(
                self._edit_session_owner, OwnershipContext()
            )

    def _release_canvas_ownership(self) -> None:
        if self._controller is not None:
            self._controller.force_cancel("edit session ended")

    def _on_edit_selected(self) -> None:
        target = self._state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            return
        layer = self._resolve_target_layer()
        if layer is None:
            return
        selected_ids = self._state.selected_ids
        if not selected_ids:
            if active_nucleus_projection_is_read_only(
                self._state
            ) and self._nucleus_object_editor is not None:
                instance_id = self._state.active_nucleus_object_id
            else:
                return
        else:
            instance_id = selected_ids[0]
        if instance_id is None or instance_id == 0:
            return
        name = "nucleus" if target == "nucleus" else "cilium"

        try:
            if (
                active_nucleus_projection_is_read_only(self._state)
                and self._nucleus_object_editor is not None
            ):
                if not self._nucleus_object_editor.begin_edit_active_object():
                    return
                object_id = int(self._state.active_nucleus_object_id)
                self._request_canvas_ownership()
                self.activate_adjust_selected()
                self.panel.show_session(
                    header=f"Editing nucleus {object_id}", session_active=True
                )
                self._set_session_footer_visible(True)
                return

            if not self._can_edit_selected_instance(
                layer=layer, instance_id=int(instance_id), target=target
            ):
                return

            self._session.start_editing(layer=layer, instance_id=instance_id)
            self._install_session_infrastructure(layer, instance_id, editing=True)
            self._request_canvas_ownership()
            self.activate_adjust_selected()
            self.panel.show_session(
                header=f"Editing {name} {instance_id}", session_active=True
            )
            self._set_session_footer_visible(True)
            self._seed_brush_size_for_target(target)
            self._apply_brush_size(layer)
        except Exception as exc:
            # Edit-session start spans fallible steps (object-editor begin,
            # session start, infrastructure install, canvas ownership, Qt
            # wiring). ``start_editing`` is transactional, so a failure already
            # leaves the session inactive and recovery is a clean reset; the
            # catch exists so the fault surfaces inline rather than propagating
            # out of the slot into Qt as an unhandled-slot console crash. The
            # full traceback is logged so a real bug is recorded, not masked.
            from napari.utils.notifications import show_error

            recover_slot_error(
                exc,
                surface=lambda failure: show_error(
                    user_facing_failure(f"Editing {name} {instance_id}", failure)
                ),
                recover=self.cancel_if_active,
                logger=session_log.get_session_logger(),
                log_message="Edit-selected session failed to start",
            )

    def _on_add_new(self) -> None:
        try:
            target = getattr(self._state, "active_annotate_target", None)
            if target not in {"cilium", "nucleus"}:
                from napari.utils.notifications import show_warning

                show_warning("Pick Nucleus or Cilium.")
                return
            layer = self._resolve_target_layer()
            if layer is None:
                from napari.utils.notifications import show_warning

                show_warning("Open an image to add to.")
                return
            target_label = "nucleus" if target == "nucleus" else "cilium"

            self._session.start_adding(layer=layer)
            self._install_session_infrastructure(
                layer, self._session.instance_id, editing=False
            )
            self._request_canvas_ownership()
            # The user picks the drawing tool explicitly: Brush
            # (Draw outline) or Closed contour (Fit to points). The
            # palette is filtered to just those two
            # entries while the ADD session is active. No
            # auto-activation here so the choice is visibly the
            # annotator's, not the plugin's.
            self.panel.show_session(
                header=f"Adding {target_label} {self._session.instance_id}",
                session_active=True,
            )
            self._set_session_footer_visible(True)
            self._seed_brush_size_for_target(target)
            self._apply_brush_size(layer)
        except Exception as exc:
            # Add-new startup spans heterogeneous steps (label allocation, layer
            # mutation, canvas ownership, Qt wiring); any of them failing must
            # surface and then reset the session to idle. Without the reset a
            # partially started session leaves is_active True, and the next
            # Add-new is refused with "a session is already active." The full
            # traceback is logged, so a real bug is recorded rather than masked.
            from napari.utils.notifications import show_error

            recover_slot_error(
                exc,
                surface=lambda failure: show_error(
                    user_facing_failure("Adding a new object", failure)
                ),
                recover=self.cancel_if_active,
                logger=session_log.get_session_logger(),
                log_message="Add-new editing failed to start",
            )

    def _on_done(self) -> None:
        if self._refuse_training_write_collision():
            return
        if self.object_edit_is_active:
            if not self._save_active_nucleus_object_edit():
                return
            self._reset_subtool_state()
            self.session_footer.hide_connectivity_refusal()
            self._set_session_footer_visible(False)
            self._release_canvas_ownership()
            self._refresh_panel_idle()
            self._notify_session_ended()
            if self._notify_done_succeeded is not None:
                self._notify_done_succeeded()
            return
        if (
            self._prepare_session_save is not None
            and not self._prepare_session_save()
        ):
            return
        if self._active_adding_session_is_empty():
            self._set_status("Choose a tool and add pixels before saving.")
            return
        self._fill_nucleus_holes_before_save()
        try:
            connectivity_ok = self._validate_active_instance_connectivity_before_save()
        except NotImplementedError as exc:
            # The connectivity check is 2-D-only; an unsupported mask shape
            # declines the save inline and leaves the session active, rather
            # than crashing the Save slot.
            self._surface_unsupported_mask_shape_for_save(exc, action="save")
            return
        if not connectivity_ok:
            # Gate failed: keep the session active and show the
            # refusal banner. The user picks an action button to
            # resolve and re-clicks Save.
            return
        self._teardown_session_infrastructure()
        saved = self._session.save()
        if saved and self._mark_annotation_mutated is not None:
            self._mark_annotation_mutated()
        self._reset_subtool_state()
        self.session_footer.hide_connectivity_refusal()
        self._release_canvas_ownership()
        self._refresh_panel_idle()
        self._notify_session_ended()
        if self._notify_done_succeeded is not None:
            self._notify_done_succeeded()

    def _on_cancel(self) -> None:
        if self.object_edit_is_active:
            self._nucleus_object_editor.cancel()
            self._reset_subtool_state()
            self.session_footer.hide_connectivity_refusal()
            self._set_session_footer_visible(False)
            self._release_canvas_ownership()
            self._refresh_panel_idle()
            self._notify_session_ended()
            return
        self._teardown_session_infrastructure()
        self._session.cancel()
        self._reset_subtool_state()
        self.session_footer.hide_connectivity_refusal()
        self._release_canvas_ownership()
        self._refresh_panel_idle()
        self._notify_session_ended()

    def activate_brush(self) -> None:
        self._subtool_activator.activate_brush()

    def activate_erase(self) -> None:
        self._subtool_activator.activate_erase()

    def activate_fill(self) -> None:
        self._subtool_activator.activate_fill()

    def activate_adjust_selected(self) -> None:
        """Default Edit-selected entry: handle-adjustment mode.

        Pins the session layer active in ``pan_zoom`` so napari routes
        clicks to the direct-manipulation handles, but does not record
        a Brush/Erase/Fill subtool. The palette correspondingly shows
        no active tile.
        """
        self._subtool_activator.activate_adjust_selected()

    def _remove_fill_click_handler(self) -> None:
        self._subtool_activator.remove_fill_click_handler()

    def _on_brush_size_um_changed(self, _size_um: float) -> None:
        layer = self._active_brush_layer()
        if layer is not None:
            self._apply_brush_size(layer)
        self._persist_active_target_brush_size()

    def _persist_active_target_brush_size(self) -> None:
        """Persist the pane's micron width for the active target.

        The width persists globally per target so a session's authoring
        width survives a restart. The annotate target decides which of
        the two persisted widths is written.
        """
        target = self._session_target() or self._state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            return
        width_um = float(self._brush_options_pane.size_um)
        field = (
            "nucleus_brush_size_um"
            if target == "nucleus"
            else "cilium_brush_size_um"
        )
        try:
            self._update_preferences(**{field: width_um})
        except (OSError, RuntimeError, ValueError):
            # A failed persist must not break the live brush; the value is
            # still applied to the layer above. A corrupt preferences file
            # raises PreferencesCorruptedError (a RuntimeError subclass)
            # when the existing widths are read back to merge the update.
            pass

    def _on_persisted_brush_size_changed(
        self, target: str, _old_um: float | None, new_um: float | None
    ) -> None:
        """Reseed the pane when the persisted width for a target changes.

        Only reseeds when the changed target is the active one and the
        change came from outside the pane (e.g. a Settings edit), so a
        live authoring value is not clobbered. ``new_um`` of ``None``
        means the width was cleared; fall back to the core default.
        """
        active = self._session_target() or self._state.active_annotate_target
        if target != active or target not in {"cilium", "nucleus"}:
            return
        width_um = (
            float(new_um)
            if new_um is not None
            else default_brush_size_um(target)
        )
        if width_um == float(self._brush_options_pane.size_um):
            return
        self._brush_options_pane.set_pixel_size_um(
            self._state.pixel_size.value,
            requirement=pixel_size_requirement(),
        )
        self._brush_options_pane.set_size_um(width_um)

    # -- Session infrastructure --

    def _install_session_infrastructure(
        self, layer: Any, instance_id: int, *, editing: bool
    ) -> None:
        if editing:
            snapshot = self._session._snapshot
            margin_px = edit_envelope_margin_px(self._state.pixel_size.value)
            self._spatial_guard = SpatialProximityGuard(
                layer=layer,
                instance_id=instance_id,
                snapshot=snapshot,
                margin_px=margin_px,
                defer_fn=lambda fn: QTimer.singleShot(0, fn),
                apply_correction=(
                    lambda corrected, count: self._apply_in_session_mask_correction(
                        layer, corrected, count
                    )
                ),
            )
        else:
            self._spatial_guard = None

        self._bind_escape(layer)
        self._install_nucleus_stroke_fill_callback(layer)

    def _teardown_session_infrastructure(self) -> None:
        self._spatial_guard = None
        self._unbind_escape()
        self._remove_fill_click_handler()
        self._remove_nucleus_stroke_fill_callback()

    def _install_nucleus_stroke_fill_callback(self, layer: Any) -> None:
        if self._session_target() != "nucleus":
            return
        callbacks = getattr(layer, "mouse_drag_callbacks", None)
        if callbacks is None:
            return
        callbacks.append(self.nucleus_stroke_fill_callback)
        self._stroke_fill_layer = layer

    def _remove_nucleus_stroke_fill_callback(self) -> None:
        layer = self._stroke_fill_layer
        self._stroke_fill_layer = None
        if layer is None:
            return
        callbacks = getattr(layer, "mouse_drag_callbacks", None)
        if callbacks is None:
            return
        try:
            callbacks.remove(self.nucleus_stroke_fill_callback)
        except ValueError:
            return

    def _session_target(self) -> str | None:
        target = getattr(self._session, "_target", None)
        if target in {"cilium", "nucleus"}:
            return target
        active = getattr(self._state, "active_annotate_target", None)
        if active in {"cilium", "nucleus"}:
            return active
        return None

    def nucleus_stroke_fill_callback(self, layer: Any, event: Any):
        """Mouse-drag callback that folds a nucleus brush stroke on release.

        Captures the pre-stroke mask on press, yields through the drag,
        and applies the close + connected-component fill on release.
        The kernel radius is pixel-size-aware and is resolved by
        ``ciliascope.instance_edit.brush_fill.close_kernel_radius_px``.
        """
        if not self._session.is_active:
            return
        if self._session_target() != "nucleus":
            return
        if getattr(layer, "mode", None) != "paint":
            return
        pre_stroke = np.asarray(layer.data).copy()
        yield
        while getattr(event, "type", None) == "mouse_move":
            yield
        self.fold_nucleus_stroke_into_active_mask(
            layer=layer, pre_stroke_mask=pre_stroke
        )

    def fold_nucleus_stroke_into_active_mask(
        self, *, layer: Any, pre_stroke_mask: np.ndarray
    ) -> bool:
        """Apply morphological close + connected-component selection.

        Returns True iff the layer data changed. The fill never fires
        for cilium targets: cilium brush mode preserves the literal
        stroke geometry the user painted.
        """
        if not self._session.is_active:
            return False
        if self._session_target() != "nucleus":
            return False
        instance_id = self._session.instance_id
        if instance_id is None or int(instance_id) == 0:
            return False
        pixel_size = self._state.pixel_size.value
        post_stroke = np.asarray(layer.data)
        label_id = int(instance_id)
        pre = np.asarray(pre_stroke_mask)
        stroke_present = bool(np.any((pre == 0) & (post_stroke == label_id)))
        if stroke_present and (pixel_size is None or pixel_size <= 0):
            requirement = pixel_size_requirement()
            self._set_status(
                "Stroke filled without close: "
                f"{requirement[0].lower()}{requirement[1:]} on the Load images tab "
                "so the brush can bridge gaps."
            )
        filled = apply_nucleus_brush_fill(
            pre_stroke_mask=pre_stroke_mask,
            post_stroke_mask=post_stroke,
            active_label_id=label_id,
            pixel_size_um=pixel_size,
        )
        if np.array_equal(filled, post_stroke):
            return False
        layer.data = filled.astype(post_stroke.dtype, copy=False)
        return True

    def _bind_escape(self, layer: Any) -> None:
        self._esc_handle = KeybindingHandle(layer, "Escape", self._esc_handler)

    def _unbind_escape(self) -> None:
        if self._esc_handle is not None:
            self._esc_handle.release()
            self._esc_handle = None

    def _esc_handler(self, _layer: Any) -> None:
        """Escape pressed while the session layer has the keyboard.

        Escape puts the active tool down and never discards strokes; only
        Discard does. An edit with nothing drawn in it is ended (see
        :meth:`escape_keeps_the_edit`).
        """
        if not self.escape_keeps_the_edit():
            self._on_cancel()
        elif self._leave_session_tool is not None:
            # The dock puts every tool down, among them Click-add and Fit
            # points, which hold the canvas outside the layer being edited.
            self._leave_session_tool()
        else:
            self.leave_active_tool()

    def escape_keeps_the_edit(self) -> bool:
        """Whether Escape leaves the open edit as it is, for Save or Discard.

        It does whenever the edit holds drawn work. An edit that has changed
        nothing is ended instead, since ending it takes nothing back, and so
        is one whose only change is a click-added object still exactly as
        the model proposed it: Escape rejects that proposal, which one click
        brings back.
        """
        if not self.has_changes():
            return False
        only_a_proposal = self._only_a_proposal_is_pending
        return not (only_a_proposal is not None and only_a_proposal())

    def has_changes(self) -> bool:
        """Whether the open edit holds anything Discard would take back.

        A nucleus object edit is held to hold changes, since its temporary
        layer keeps no starting copy to compare with.
        """
        if self.object_edit_is_active:
            return True
        return self._session.has_changes()

    def leave_active_tool(self) -> None:
        """Put down Brush, Erase or Fill and keep the edit open with its strokes.

        The session layer returns to ``pan_zoom`` with the edited object
        still selected, and the palette shows no active tile.
        """
        if not self._session.is_active and not self.object_edit_is_active:
            return
        self._subtool_activator.activate_adjust_selected()
        if self._tool_palette is not None:
            self._tool_palette.clear_active_tool()
            self._tool_palette.refresh_enablement()

    def _capture_overlap_on_save(
        self,
        pre_stroke: np.ndarray,
        post_stroke: np.ndarray,
        active_id: int,
        target: str,
    ) -> None:
        """Fold a saved edit session's same-target collision into masks.

        Routed from ``EditSession.save`` for object-backed targets; the
        controller no-ops when the stroke displaced no other instance.
        """

        controller = self._overlap_controllers.get(target)
        if controller is None:
            return
        controller.capture_stroke_overlap(
            self._state,
            pre_stroke=pre_stroke,
            post_stroke=post_stroke,
            active_id=active_id,
        )
        # The deliberate save derives accepted, annotator-drawn records for the
        # instances now sharing pixels and drops the records of any that no
        # longer overlap. Identity is a sample-level fact enforced at export, so
        # no per-save reviewer is threaded here.
        controller.save_overlap_records(self._state)
        if self._nucleus_object_overlay is not None:
            self._nucleus_object_overlay.refresh()
        if self._cilium_overlap_overlay is not None:
            self._cilium_overlap_overlay.refresh()

    def _on_session_saved(
        self,
        *,
        affected_ids: set[int],
        target: str | None = None,
        restore_relationships: bool = False,
    ) -> None:
        """Called after EditSession.save() with the affected label IDs."""
        if not affected_ids:
            return
        target = target or self._state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            raise RuntimeError("Edit session save requires a target chosen in Masks.")
        if restore_relationships:
            if target == "nucleus":
                self._mask_coordinator.refresh_restored_nucleus_mask_edit(
                    affected_ids
                )
            else:
                self._mask_coordinator.refresh_restored_cilium_mask_edit(
                    affected_ids
                )
            # Undoing a saved edit changes the masks as much as saving it
            # did, so it is reported the same way: the working copy and the
            # folder would otherwise go on holding the undone objects.
            if self._mark_annotation_mutated is not None:
                self._mark_annotation_mutated()
            return
        if target == "nucleus":
            self._mask_coordinator.invalidate_nucleus_mask_edit(affected_ids)
        else:
            self._mask_coordinator.invalidate_cilium_mask_edit(affected_ids)
        # The session is the unit of edit work; bootstrap runs once per
        # save with the completed mask state, instead of on every paint
        # stroke. The signature-cache inside maybe_auto_bootstrap is
        # the no-op guard when nothing about the layer data changed.
        # ``record_history=False`` keeps the save and its derived
        # predictions on a single undo entry: the EditSession.save()
        # snapshot already captured the pre-edit mask and link state.
        # A save that commits a split leaves the run to the hold that
        # follows it (``hold_records_to_split``), which runs the rule with
        # the split cilia as the hold leaves them, as the Split fragments
        # action outside an edit does.
        if self._saving_a_split:
            return
        self._mask_coordinator.maybe_auto_bootstrap_parent_links(
            record_history=False
        )

    # -- Automatic in-session mask correction --

    def _apply_in_session_mask_correction(
        self, layer: Any, corrected: np.ndarray, count: int
    ) -> None:
        """Single shell path for applying an automatic in-session mask
        correction. The spatial proximity guard computes a corrected mask
        through the headless core and routes the result here.

        Reassigning ``layer.data`` (rather than writing it in place) fires
        napari's data event so the canvas redraws the reverted pixels; an
        in-place write would leave the stray stroke visible on screen and
        bypass the event system entirely. The status line announces the
        correction so it is never silent. Within an active session the
        mask-content handler is suppressed, so this data event does not
        re-enter the free-paint dirty bookkeeping -- the session save is
        the edit's commit point.

        A deferred check that fires after the session has been torn down is
        inert: the session no longer suppresses the mask-content handler, so
        applying a stale correction here would re-enter the free-paint path
        un-suppressed and could disturb the saved mask. Skip it.
        """
        if not self._session.is_active:
            return
        layer.data = np.asarray(corrected)
        target = self._session_target() or "cilium"
        pixels = "1 pixel" if count == 1 else f"{count} pixels"
        self._set_status(
            f"Stroke too far from {target} {self._session.instance_id}; {pixels} not kept. "
            "Use Add new for a separate object."
        )

    # -- Paint event routing for spatial guard --

    def on_paint_event_during_session(self, _event: Any = None) -> None:
        """Called from the widget's paint event handler during a session.

        Routes to the spatial guard for deferred correction.
        """
        if self._spatial_guard is not None:
            self._spatial_guard.schedule_check()

    # -- Fill tool routing --

    def do_fill_at_cursor(self, row: int, col: int) -> None:
        """Execute the fill tool at the given mask coordinate."""
        if not self._session.is_active:
            return
        layer = self._session.layer
        instance_id = self._session.instance_id
        guard_bbox = (
            self._spatial_guard.guard_bbox
            if self._spatial_guard is not None
            else None
        )
        count = fill_at_point(
            layer=layer,
            row=row,
            col=col,
            fill_label=instance_id,
            guard_bbox=guard_bbox,
        )
        if count > 0:
            # ``fill_at_point`` writes through ``layer.data[r_slice, c_slice]
            # [...]`` which is an in-place numpy edit; napari does not see
            # a layer-data event on that path. Reassigning ``layer.data``
            # to a copy of itself fires the ``events.data`` callback so
            # napari's canvas redraws the mask. (The selection overlay
            # stays frozen for the rest of the session; thaw will refresh
            # it on save.)
            layer.data = np.asarray(layer.data).copy()
            self._set_status(f"Filled {count} pixels.")
        else:
            self._set_status("Nothing to fill at click position.")

    # -- Tab switch / dock close --

    def auto_save_if_active(self, reason: str = "transition") -> bool:
        """Auto-save before a guarded transition.

        Returns ``False`` when the active instance cannot be saved,
        leaving callers responsible for aborting the transition that
        requested the save.
        """

        if self._refuse_training_write_collision():
            return False
        if self.object_edit_is_active:
            if not self._save_active_nucleus_object_edit():
                return False
            self._reset_subtool_state()
            self.session_footer.hide_connectivity_refusal()
            self._set_session_footer_visible(False)
            self._release_canvas_ownership()
            self._refresh_panel_idle()
            self._notify_session_ended()
            return True
        if not self._session.is_active:
            return True
        if (
            self._prepare_session_save is not None
            and not self._prepare_session_save()
        ):
            return False
        self._fill_nucleus_holes_before_save()
        try:
            connectivity_ok = self._validate_active_instance_connectivity_before_save()
        except NotImplementedError as exc:
            self._surface_unsupported_mask_shape_for_save(exc, action=reason)
            return False
        if not connectivity_ok:
            del reason
            self._set_status("The edited object is in pieces; choose an option above first.")
            return False
        history = self._workspace_history
        depth_before = (
            history.depth()
            if history is not None and hasattr(history, "depth")
            else None
        )
        self._teardown_session_infrastructure()
        saved = self._session.save()
        if saved and self._mark_annotation_mutated is not None:
            self._mark_annotation_mutated()
        if (
            saved
            and history is not None
            and depth_before is not None
            and hasattr(history, "push_boundary_marker")
            and history.depth() > depth_before
        ):
            history.push_boundary_marker(label="auto-save on tab switch")
        self._reset_subtool_state()
        self.session_footer.hide_connectivity_refusal()
        self._release_canvas_ownership()
        self._refresh_panel_idle()
        self._notify_session_ended()
        return True

    def _refuse_training_write_collision(self) -> bool:
        if not self._session.is_active and not self.object_edit_is_active:
            return False
        train_form = self._train_tab
        if train_form is None or not train_form.is_running():
            return False
        sample_id = self._state.identity.sample_id
        if not sample_id:
            return False
        active_sample_ids = getattr(train_form, "active_sample_ids", None)
        if not callable(active_sample_ids):
            return False
        if str(sample_id) not in {str(item) for item in active_sample_ids()}:
            return False
        self.session_footer.show_training_write_refusal(_TRAINING_WRITE_REFUSAL)
        self._set_status(_TRAINING_WRITE_REFUSAL)
        return True

    def _save_active_nucleus_object_edit(self) -> bool:
        if self._nucleus_object_editor is None:
            return True
        return bool(self._nucleus_object_editor.save())

    def cancel_if_active(self, *, release_canvas_owner: bool = True) -> None:
        """Discard an active brush edit when another canvas tool takes over."""
        if self.object_edit_is_active:
            self._nucleus_object_editor.cancel()
            self._reset_subtool_state()
            self.session_footer.hide_connectivity_refusal()
            self._set_session_footer_visible(False)
            self._refresh_panel_idle()
            self._notify_session_ended()
            if release_canvas_owner:
                self._release_canvas_ownership()
            return
        if self._session.is_active:
            self._teardown_session_infrastructure()
            self._session.cancel()
            self._reset_subtool_state()
            self.session_footer.hide_connectivity_refusal()
            self._refresh_panel_idle()
            self._notify_session_ended()
            if release_canvas_owner:
                self._release_canvas_ownership()

    def _active_adding_session_is_empty(self) -> bool:
        if (
            not self._session.is_active
            or self._session.mode is not EditMode.ADDING
        ):
            return False
        layer = self._session.layer
        instance_id = self._session.instance_id
        if layer is None or instance_id is None:
            return True
        return not np.any(np.asarray(layer.data) == int(instance_id))

    def suspend_object_edit_canvas_owner(self) -> None:
        if not self.object_edit_is_active:
            return
        self._remove_fill_click_handler()
        self._reset_subtool_state()
        self.session_footer.hide_connectivity_refusal()

    def suspend_session_canvas_owner_for_boundary_fit(self) -> None:
        """Let a boundary-fit owner use the canvas without ending the session."""
        if not self._session.is_active:
            return
        self._remove_fill_click_handler()
        self._reset_subtool_state()
        self.session_footer.hide_connectivity_refusal()

    def _reset_subtool_state(self) -> None:
        self._subtool_activator.reset_state()

    def _notify_session_ended(self) -> None:
        if self._on_session_ended is not None:
            self._on_session_ended()

    # -- Helpers --

    def _resolve_target_layer(self) -> Any | None:
        target = self._state.active_annotate_target
        if target not in {"cilium", "nucleus"}:
            return None
        # Delegate to the same resolver Annotate selection uses so the
        # edit session and the rest of the Annotate flow agree on which
        # Labels layer represents the active target. Otherwise a
        # cilium-companion schema can route Annotate clicks to one
        # layer and start the edit session on a different one.
        return self._target_router.target_layer_for(target)

    def _refresh_panel_idle(self) -> None:
        has_target = self._resolve_target_layer() is not None
        has_selection = len(tuple(self._state.selected_ids or ())) >= 1
        add_disabled_reason = add_new_blocker(
            self._state, self._target_router.target_layer_for
        )
        edit_disabled_reason = None
        if (
            active_nucleus_projection_is_read_only(self._state)
            and self._nucleus_object_editor is not None
        ):
            has_selection = self._nucleus_object_editor.can_edit_active_object()
            edit_disabled_reason = (
                None if has_selection else SELECT_NUCLEUS_OBJECT_REASON
            )
        self.panel.show_idle(
            has_selection=has_selection,
            has_target=has_target,
            target=self._state.active_annotate_target,
            add_disabled_reason=add_disabled_reason,
            edit_disabled_reason=edit_disabled_reason,
        )
        self._set_session_footer_visible(False)

    def _apply_brush_size(self, layer: Any) -> None:
        """Set the layer brush from the pane's micron width for the target.

        The conversion lives in the headless core
        (``ciliascope.instance_edit.stroke_size_px``). With a pixel size the
        authored micron width converts to pixels; without one the stroke
        falls back to the target's fixed pixel default so the brush is
        never blocked on calibration. The pane mirrors the same fallback
        in its readout.
        """
        target = self._brush_target()
        self._brush_options_pane.set_fallback_px(default_brush_size_px(target))
        self._brush_options_pane.set_pixel_size_um(
            self._state.pixel_size.value,
            requirement=pixel_size_requirement(),
        )
        layer.brush_size = stroke_size_px(
            target=target,
            brush_size_um=self._brush_options_pane.size_um,
            pixel_size_um=self._state.pixel_size.value,
        )

    def _brush_target(self) -> str:
        target = self._session_target() or getattr(
            self._state, "active_annotate_target", None
        )
        if target in {"cilium", "nucleus"}:
            return target
        raise RuntimeError("Brush sizing requires a target chosen in Masks.")

    def on_pixel_size_changed(self) -> None:
        """Re-source the brush pixel diameter after a pixel-size change.

        The authored micron width does not change, but the pixel
        diameter it maps to does. Refreshes the pane readout and, when a
        session layer is active, re-applies the converted brush so the
        physical brush footprint stays constant across a recalibration.
        """
        self._brush_options_pane.set_pixel_size_um(
            self._state.pixel_size.value,
            requirement=pixel_size_requirement(),
        )
        layer = self._active_brush_layer()
        if layer is not None:
            self._apply_brush_size(layer)

    def _active_brush_layer(self) -> Any | None:
        if self._session.is_active:
            return self._session.layer
        if self.object_edit_is_active and self._nucleus_object_editor is not None:
            return self._nucleus_object_editor.temporary_layer
        return None

    def _seed_brush_size_for_target(self, target: str | None) -> None:
        """Seed the pane's micron width from persisted preferences.

        Called at session start so the annotator's saved per-target
        width is the brush they get. Falls back to the core default when
        nothing is persisted.
        """
        resolved = target if target in {"cilium", "nucleus"} else "cilium"
        try:
            prefs = self._load_preferences()
        except Exception:
            width_um = default_brush_size_um(resolved)
        else:
            width_um = prefs.brush_size_um_for_target(resolved)
        self._brush_options_pane.set_fallback_px(default_brush_size_px(resolved))
        self._brush_options_pane.set_pixel_size_um(
            self._state.pixel_size.value,
            requirement=pixel_size_requirement(),
        )
        self._brush_options_pane.set_size_um(width_um)

    def _fill_nucleus_holes_before_save(self) -> None:
        if not self._session.is_active:
            return
        target = self._session_target()
        if target not in {"cilium", "nucleus"}:
            raise RuntimeError("Save-time hole fill requires a target chosen in Masks.")
        if target != "nucleus":
            return
        layer = self._session.layer
        instance_id = self._session.instance_id
        if layer is None or instance_id is None:
            return
        # Hole fill is a 2-D operation. Stack-schema masks are refused by
        # the connectivity gate that runs later in the save flow; skip
        # the fill here so that gate, not the fill primitive, reports the
        # unsupported shape.
        if np.asarray(layer.data).ndim != 2:
            return
        count = fill_all_interior_holes(layer=layer, fill_label=int(instance_id))
        if count > 0:
            # In-place fills do not fire napari's data event; force one
            # by reassigning ``layer.data`` so the canvas redraws.
            layer.data = np.asarray(layer.data).copy()

    def _can_edit_selected_instance(
        self, *, layer: Any, instance_id: int, target: str
    ) -> bool:
        """Pre-flight refusal at EDIT_SELECTED entry: refuse to start
        the session if the selected instance already spans more than
        one 8-connected component. The Save-time gate would catch
        the same condition later, but doing it here avoids putting
        the layer into a paint mode the annotator cannot escape
        without a Save attempt or Discard."""

        data = np.asarray(layer.data)
        if data.ndim != 2:
            # The Save gate would refuse a stack-schema mask on shape, so
            # the EDIT_SELECTED entry must not silently start a session on
            # one.
            self._set_status(
                "Masks with several planes cannot be edited."
            )
            return False
        footprint = data == int(instance_id)
        if not np.any(footprint):
            return True
        n_components = count_connected_components(footprint, connectivity=8)
        if n_components <= 1:
            return True
        name = "nucleus" if target == "nucleus" else "cilium"
        type_noun = "regions" if target == "nucleus" else "segments"
        clean_action = (
            "Use Split fragments to clean up first."
            if target == "nucleus"
            else "Split fragments or re-trace before editing."
        )
        self._set_status(
            f"Cannot edit {name} {int(instance_id)}: it has "
            f"{n_components} disconnected {type_noun}. {clean_action}"
        )
        return False

    def _validate_active_instance_connectivity_before_save(self) -> bool:
        """Return True if the active instance is one 8-connected
        component, ready to save. Otherwise show the connectivity
        refusal banner with action handlers and return False so the
        caller (Save / auto-save) refuses to proceed."""

        if not self._session.is_active:
            return True
        layer = self._session.layer
        instance_id = self._session.instance_id
        target = self._session_target()
        if target not in {"cilium", "nucleus"}:
            raise RuntimeError(
                "Save-time connectivity check requires a target chosen in Masks."
            )
        if layer is None or instance_id is None:
            return True

        data = np.asarray(layer.data)
        # Stack-schema masks are 3-D ((N, H, W) boolean planes); the
        # label-image gate is implemented for the 2-D case only. Both
        # registered schemas are label-image. Rejecting on ndim rather than
        # on schema id keeps the dispatch independent of whatever a stack
        # mask schema ends up being called.
        if data.ndim != 2:
            raise NotImplementedError(
                "Save-time connectivity check supports 2-D label-image "
                f"masks only; got ndim={data.ndim}. Stack-schema "
                "masks are handled by the stack-extension plan."
            )
        footprint = data == int(instance_id)
        if not np.any(footprint):
            return True
        n_components = count_connected_components(footprint, connectivity=8)
        if n_components <= 1:
            return True
        # Wrap-merge is offered for nucleus targets only. Cilium
        # fragments are intentionally refused at this gate because a
        # 2-D blob produced by wrap-merging two cilium segments has
        # a skeleton diameter that no longer corresponds to cilium
        # length, the same scientific constraint enforced by
        # wrap_merge_nucleus_instances at the measurement layer.
        on_wrap_merge: Callable[[int], None] | None = None
        initial_wrap_radius_px: int | None = None
        if target == "nucleus":
            on_wrap_merge = self._on_save_gate_wrap_merge_with_persist
            try:
                initial_wrap_radius_px = (
                    self._load_preferences().nucleus_wrap_radius_px
                )
            except (OSError, RuntimeError, ValueError):
                initial_wrap_radius_px = None
        self.session_footer.show_connectivity_refusal(
            instance_id=int(instance_id),
            component_count=n_components,
            target=target,
            on_split=self._on_save_gate_split,
            on_keep_editing=self._on_save_gate_keep_editing,
            on_wrap_merge=on_wrap_merge,
            initial_wrap_radius_px=initial_wrap_radius_px,
        )
        return False

    def _surface_unsupported_mask_shape_for_save(
        self, exc: NotImplementedError, *, action: str
    ) -> None:
        """Decline a save the connectivity gate can't run on this mask shape.

        The gate supports 2-D label-image masks; a 3-D stack-schema mask is not
        handled yet. Surface the refusal inline and leave the session active so
        the annotator continues, rather than the unsupported-shape signal
        escaping the slot and stranding the session.
        """
        recover_slot_error(
            exc,
            surface=lambda _exc: self._set_status(
                "This mask shape cannot be saved; keep editing or Discard."
            ),
            logger=session_log.get_session_logger(),
            log_message="save connectivity gate: unsupported mask shape",
        )

    # -- Save-gate action handlers (banner buttons) --

    def _on_save_gate_split(self) -> None:
        """Apply ``split_multicomponent_ids`` to the active layer and
        re-trigger Save. The layer mutation happens before
        ``_session.save()`` so the resulting LabelDelta captures
        the split-induced relabels as part of one undo entry. The
        widened dtype that ``split_multicomponent_ids`` may return is
        adopted by the layer rather than truncated back; on the rare
        layer where fresh ids exceed the original dtype's max, the
        cast back would silently zero those pixels."""

        if not self._session.is_active:
            return
        layer = self._session.layer
        if layer is None:
            return
        target = self._session_target()
        new_data, splits = split_multicomponent_ids(np.asarray(layer.data))
        if splits:
            layer.data = new_data
        self._saving_a_split = bool(splits) and target in {"cilium", "nucleus"}
        try:
            self._on_done()
        finally:
            self._saving_a_split = False
        if splits and not self._session.is_active and target in {"cilium", "nucleus"}:
            # The save has stored the split; the records of the split object
            # are then held to the rule every split follows, which the save
            # of an ordinary edit does not apply.
            changes = self._mask_coordinator.hold_records_to_split(
                {target: tuple(splits)}
            )
            said = " ".join(
                sentence
                for sentence in (
                    relinked_parents_sentence(changes.relinked),
                    equally_near_pieces_sentence(changes.cleared_links_equally_near),
                    cleared_records_sentence(
                        changes.cleared_links, changes.cleared_basal
                    ),
                )
                if sentence
            )
            if said:
                if self._show_masks_note is not None:
                    # Said in the Masks tab, as the Split fragments action
                    # outside an edit says it: the footer line of the save
                    # that follows would replace it within the second.
                    self._show_masks_note(
                        f"{separate_labels_sentence({target: tuple(splits)})} {said}",
                        frozenset(int(record.source_id) for record in splits),
                        target,
                    )
                else:
                    self._set_status(said)
                if self._mark_annotation_mutated is not None:
                    self._mark_annotation_mutated()

    def _on_save_gate_wrap_merge_with_persist(self, radius_px: int) -> None:
        """Persist the chosen radius to user preferences and apply the
        wrap-merge. The radius is written through the session preference
        updater so an imaging protocol's typical wrap-bridge size survives a
        sample switch; the wrap itself reuses the existing handler.

        Preference IO surfaces three distinct failure shapes:
        ``OSError`` for an unreadable / unwritable file, the
        ``PreferencesCorruptedError`` (``RuntimeError`` subclass) a
        preference read raises when both the file and its ``.bak`` are
        unparseable, and ``ValueError`` for any coerce-
        time refusal at save. None of those failures should block the
        user's current Save action: the wrap-merge runs regardless.
        """

        if int(radius_px) <= 0:
            return
        try:
            self._update_preferences(nucleus_wrap_radius_px=int(radius_px))
        except (OSError, RuntimeError, ValueError):
            pass
        self._on_save_gate_wrap_merge(radius_px=int(radius_px))

    def _on_save_gate_wrap_merge(self, *, radius_px: int) -> None:
        """Wrap-merge the multi-component active nucleus instance
        using an explicit radius, then re-trigger Save."""

        if not self._session.is_active:
            return
        layer = self._session.layer
        instance_id = self._session.instance_id
        if layer is None or instance_id is None:
            return
        data = np.asarray(layer.data)
        if not np.any(data == int(instance_id)):
            return
        try:
            merged = wrap_merge_multicomponent_nucleus(
                data,
                instance_id=int(instance_id),
                radius_px=radius_px,
            )
        except ValueError as err:
            self._set_status(user_facing_failure("Wrap-merge", err))
            return
        layer.data = merged
        self._on_done()

    def _on_save_gate_keep_editing(self) -> None:
        """Dismiss the connectivity-refusal banner without changing
        the layer. The session stays active and the user can continue
        editing. Re-clicking Save with the violation unresolved
        re-shows the banner."""

        return None

    def refresh_panel_selection_state(self) -> None:
        """Update panel enabled state when selection changes."""
        if self._session.is_idle:
            self._refresh_panel_idle()
