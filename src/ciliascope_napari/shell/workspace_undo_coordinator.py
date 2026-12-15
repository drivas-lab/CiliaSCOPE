"""Workspace undo wiring for the composed napari widget."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ciliascope_napari.shared.editing_tools.history_ids import (
    BRUSH_CILIUM_HISTORY_ID,
    BRUSH_NUCLEUS_HISTORY_ID,
    CILIUM_TRACE_POINTS_HISTORY_ID,
    LIVEWIRE_HISTORY_ID,
    SMART_ADD_HISTORY_ID,
)


class WorkspaceUndoCoordinator:
    def __init__(
        self,
        *,
        history: Any,
        state: Any,
        instance_edit_section: Any,
        closed_contour_section: Any,
        cilium_trace_section: Any,
        linking_section: Any,
        basal_body_section: Any,
        smart_add_section: Any,
        brush_recorder: Any,
        smart_add_coordinator: Any,
        livewire_tool: Any,
        mask_coordinator: Any,
        selection_overlay: Any,
        target_router: Any,
        workspace_undo_button: Callable[[], Any | None],
        show_run_tab: Callable[[], None],
        on_instance_edit_applied: Callable[[], None],
        on_split_state_changed: Callable[[], None],
        on_closed_contour_edit_recorded: Callable[[], None],
        on_annotation_mutated: Callable[[], None],
    ) -> None:
        self._history = history
        self._state = state
        self._instance_edit_section = instance_edit_section
        self._closed_contour_section = closed_contour_section
        self._cilium_trace_section = cilium_trace_section
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._smart_add_section = smart_add_section
        self._brush_recorder = brush_recorder
        self._smart_add_coordinator = smart_add_coordinator
        self._livewire_tool = livewire_tool
        self._mask_coordinator = mask_coordinator
        self._selection_overlay = selection_overlay
        self._target_router = target_router
        self._workspace_undo_button = workspace_undo_button
        self._show_run_tab = show_run_tab
        self._on_instance_edit_applied = on_instance_edit_applied
        self._on_split_state_changed = on_split_state_changed
        self._on_closed_contour_edit_recorded = on_closed_contour_edit_recorded
        self._on_annotation_mutated = on_annotation_mutated
        self.workspace_mask_layer: Any | None = None
        self.workspace_nucleus_mask_layer: Any | None = None

    def wire(self) -> None:
        """Register section undo handlers and cross-section UI callbacks."""
        self._history.register(
            "instance_edit",
            undo_fn=self._instance_edit_section.undo,
            undo_receives_token=True,
            can_undo_fn=self._instance_edit_section.can_undo,
        )
        self._history.register(
            "closed_contour",
            undo_fn=self._closed_contour_section.undo,
            can_undo_fn=self._closed_contour_section.can_undo,
        )
        self._history.register(
            CILIUM_TRACE_POINTS_HISTORY_ID,
            undo_fn=self._cilium_trace_section.undo_last_point,
            can_undo_fn=self._cilium_trace_section.can_undo_point,
        )
        # Each placed trace dot records one entry so Ctrl+Z removes the
        # most recent dot; committing or clearing the trace discards the
        # remaining dot entries (the committed cilium is owned by the
        # mask-edit history from that point).
        self._cilium_trace_section.on_point_recorded = (
            lambda: self.record_edit(CILIUM_TRACE_POINTS_HISTORY_ID)
        )
        self._cilium_trace_section.on_points_discarded = (
            lambda: self._history.discard_section_actions(
                CILIUM_TRACE_POINTS_HISTORY_ID
            )
        )
        self._history.register(
            "linking",
            undo_fn=self._linking_section.undo,
            undo_receives_token=True,
            can_undo_fn=self._linking_section.can_undo,
        )
        self._history.register(
            "basal_body",
            undo_fn=self._basal_body_section.undo,
            undo_receives_token=True,
            can_undo_fn=self._basal_body_section.can_undo,
        )
        self._history.register(
            BRUSH_CILIUM_HISTORY_ID,
            undo_fn=lambda token: self._brush_recorder.undo_brush_edit(
                "cilium",
                token=token,
            ),
            undo_receives_token=True,
            can_undo_fn=lambda token: self._brush_recorder.can_undo_brush_edit(
                "cilium",
                token=token,
            ),
        )
        self._history.register(
            BRUSH_NUCLEUS_HISTORY_ID,
            undo_fn=lambda token: self._brush_recorder.undo_brush_edit(
                "nucleus",
                token=token,
            ),
            undo_receives_token=True,
            can_undo_fn=lambda token: self._brush_recorder.can_undo_brush_edit(
                "nucleus",
                token=token,
            ),
        )
        self._history.register(
            SMART_ADD_HISTORY_ID,
            undo_fn=self._smart_add_coordinator.undo_smart_add_edit,
            undo_receives_token=True,
            can_undo_fn=self._smart_add_coordinator.can_undo_smart_add_edit,
        )
        self._history.register(
            LIVEWIRE_HISTORY_ID,
            undo_fn=self._livewire_tool.undo_livewire_edit,
            can_undo_fn=self._livewire_tool.can_undo_livewire_edit,
        )

        self._instance_edit_section.edit_recorded.connect(
            lambda: self.record_edit(
                "instance_edit",
                token=self._instance_edit_section.latest_workspace_token(),
            )
        )
        self._instance_edit_section.edit_applied.connect(self._on_instance_edit_applied)
        self._instance_edit_section.split_state_changed.connect(self._on_split_state_changed)
        self._closed_contour_section.edit_recorded.connect(self._on_closed_contour_edit_recorded)
        self._linking_section.edit_recorded.connect(
            lambda: self.record_edit(
                "linking",
                token=self._linking_section.latest_workspace_token(),
            )
        )
        self._basal_body_section.edit_recorded.connect(
            lambda: self.record_edit(
                "basal_body",
                token=self._basal_body_section.latest_workspace_token(),
            )
        )
        self._smart_add_section.reject_last_add_button.clicked.connect(
            self._smart_add_coordinator.reject_last_smart_add
        )
        self._smart_add_section.run_tab_requested.connect(self._show_run_tab)
        self._smart_add_section.overlap_existing_requested.connect(
            self._smart_add_coordinator.choose_existing_smart_add_overlap
        )
        self._smart_add_section.overlap_prediction_requested.connect(
            self._smart_add_coordinator.choose_prediction_smart_add_overlap
        )
        self._smart_add_section.import_filtered_requested.connect(
            self._smart_add_coordinator.import_filtered_nucleus
        )
        self._instance_edit_section.selection_changed.connect(
            self._mask_coordinator.refresh_tool_palette_enablement
        )
        self._instance_edit_section.selection_changed.connect(self._selection_overlay.refresh)
        self._instance_edit_section.selection_changed.connect(
            self._target_router.refresh_palette_action_state
        )

    def record_edit(self, section_id: str, *, token: object | None = None) -> None:
        self._history.record(section_id, token=token)
        self._smart_add_section.set_rejectable(
            self._smart_add_coordinator.can_reject_latest_smart_add()
        )

    def remember_mask_layers(self) -> None:
        if self._state.layers.mask_layer is not None:
            self.workspace_mask_layer = self._state.layers.mask_layer
        if self._state.layers.nucleus_mask_layer is not None:
            self.workspace_nucleus_mask_layer = self._state.layers.nucleus_mask_layer

    def clear_mask_layers(self) -> None:
        self.workspace_mask_layer = None
        self.workspace_nucleus_mask_layer = None

    def undo_latest(self) -> None:
        # Centerlines follow the mask geometry restored by the undo step.
        self._mask_coordinator.begin_undo()
        try:
            self._history.undo()
        finally:
            self._mask_coordinator.end_undo()
        self._instance_edit_section.invalidate_split_preview_if_stale()

    def refresh_undo_button(self) -> None:
        button = self._workspace_undo_button()
        if button is None:
            return
        enabled = self._history.can_undo()
        button.setEnabled(enabled)
        if enabled:
            button.setToolTip("Undo the most recent annotation edit")
        else:
            button.setToolTip("No annotation edit to undo for the current sample.")
