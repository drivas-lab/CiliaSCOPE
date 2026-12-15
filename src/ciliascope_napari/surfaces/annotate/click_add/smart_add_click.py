"""Click-add prediction import coordination.

Owns the click-add import workflow (prediction component import,
local prompt inference, overlap resolution, filtered-nucleus override).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.knowledge.channels.input_bindings import (
    NUCLEUS_RUNNER_BINDING,
    cilium_model_channel_refusal,
)
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.sample_package import (
    ImportedPredictionSource,
    NucleusInstanceProvenance,
    nucleus_pixel_digest,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.object_projection import nearest_pixel_to_point
from ciliascope.errors import InputRefusal
from ciliascope.inference.postprocess.local_prompt import (
    LocalPromptCrop,
    crop_around_click,
    select_nearest_instance_to_click,
)
from ciliascope.inference.postprocess.nucleus_postprocess import (
    NucleusPostprocessResult,
    NucleusRecoveryRecord,
    postprocess_nucleus_prediction_for_editing,
)
from ciliascope.instance_edit.fill import fill_all_interior_holes_in_array
from ciliascope.instance_edit.prediction_import import (
    PredictionImportResult,
    align_imported_prediction_mask,
    import_prediction_component,
    import_prediction_pixels,
)
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.runtime.child_env import CILIUM_PROFILE_ID_ENV_VAR
from ciliascope.runtime.runner_contract import get_inference_runner
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope_napari.shared.editing_tools.history_ids import SMART_ADD_HISTORY_ID
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.layers.points import (
    add_points_layer,
    set_sliced_layer_data,
)
from ciliascope.state.annotation_state import (
    AnnotationState,
)
from ciliascope.state.annotation_state import (
    cilium_model_image_layer,
    image_layer_for_marker as _image_layer_for_marker,
)
from ciliascope.state.edit_history import LabelDelta
from ciliascope.state.object_mask_snapshot import (
    restore_object_state,
    snapshot_object_state,
)
from ciliascope.state.registries.basal_body_registry import BasalBodyFullSnapshotToken
from ciliascope.state.registries.link_registry import LinkFullSnapshotToken
from ciliascope.state.registries.prediction_registry import PredictionRegistry
from ciliascope.state.workspace_history import WorkspaceEditHistory
from ciliascope_napari.surfaces.run.profile_resolver import RUNNER_NOT_REGISTERED
from ciliascope_napari.surfaces.annotate.click_add.smart_add import (
    SmartAddInferenceResult,
    SmartAddInferenceWorker,
)

_LOG = logging.getLogger("ciliascope_napari")

_SMART_ADD_HISTORY_ID = SMART_ADD_HISTORY_ID
_SMART_ADD_PREVIEW_LAYER_NAME = "Click preview (not saved)"
_STAMP_CURRENT_IMPORTED_SOURCE = object()
# Passed as ``arc_fit`` for cilium targets, which carry no nucleus
# provenance, so the provenance tuple is left untouched.
_PROVENANCE_UNCHANGED = object()

# The smart-add history retains one entry per saved click-add so the
# annotator can undo a recent import. Each entry is stored as a pair of
# pixel-delta records, not full pre-edit masks, so the per-entry cost
# scales with edited pixels rather than canvas size. Two bounds keep
# total memory tractable: an operation-count cap matching the EditHistory
# brush-stroke history, and a serialized-byte cap so a single oversized
# import refuses admission rather than evicting every prior entry.
_MAX_SMART_ADD_HISTORY_OPS = 32
_MAX_SMART_ADD_HISTORY_BYTES = 16 * 1024 * 1024

def _has_alt_modifier(modifiers: tuple) -> bool:
    for modifier in modifiers:
        text = str(modifier)
        if text == "Alt" or text.endswith(".AltModifier") or "AltModifier" in text:
            return True
    return False


def _nucleus_provenance_with(
    records: tuple[NucleusInstanceProvenance, ...],
    nucleus_id: int,
    replacement: NucleusInstanceProvenance | None,
) -> tuple[NucleusInstanceProvenance, ...]:
    """Return ``records`` with the entry for ``nucleus_id`` set to ``replacement``.

    Records for other nuclei keep their values and order. A replacement for
    an id with no prior record is appended; ``None`` drops the id's record.
    """

    merged: list[NucleusInstanceProvenance] = []
    placed = False
    for record in records:
        if int(record.nucleus_id) != int(nucleus_id):
            merged.append(record)
        elif replacement is not None and not placed:
            merged.append(replacement)
            placed = True
    if replacement is not None and not placed:
        merged.append(replacement)
    return tuple(merged)


def _imported_mask_for_noop_history(
    previous: np.ndarray | None,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    if previous is None:
        return np.zeros(shape, dtype=dtype)
    return np.asarray(previous).copy()


@dataclass
class _SmartAddPreSaveState:
    """Pre-save snapshot held by transient click contexts.

    Carries the full pre-edit mask arrays because the in-flight overlap
    / filtered-nucleus contexts still need to compare them against the
    live canvas state before deciding which branch to take. The arrays
    are discarded at save time when the surviving
    ``_SmartAddEditRecord`` is built from the diff.
    """

    target: str
    layer: Any
    old_mask: np.ndarray
    previous_imported_mask: np.ndarray | None
    selected_ids: tuple[int, ...]
    selected_label: int
    link_full_snapshot_token: LinkFullSnapshotToken
    basal_body_full_snapshot_token: BasalBodyFullSnapshotToken
    object_masks: dict[int, BBoxMask]
    object_records: dict[int, object]
    last_exported_sample_id: str | None
    current_export_revision: int
    last_exported_revision: int | None
    last_exported_package_dir: Path | None
    last_exported_package_fingerprint: str | None
    previous_imported_source: ImportedPredictionSource | None = None


@dataclass(frozen=True)
class _SmartAddEditRecord:
    """One entry in ``_smart_add_history``.

    Stores only the pixels that changed during the save so that long
    annotation sessions do not retain a full canvas mask per click. Undo
    reads the current layer state, applies ``mask_delta.restore`` (which
    writes prior values at the changed coordinates), and pushes the
    result back to the layer. Imported-mask handling mirrors the same
    pattern, with ``previous_imported_was_none`` tracking the case where
    no imported mask existed before the click.
    """

    target: str
    layer: Any
    mask_delta: LabelDelta
    imported_delta: LabelDelta
    previous_imported_was_none: bool
    previous_imported_source: ImportedPredictionSource | None
    mask_shape: tuple[int, ...]
    mask_dtype: np.dtype
    selected_ids: tuple[int, ...]
    selected_label: int
    link_full_snapshot_token: LinkFullSnapshotToken
    basal_body_full_snapshot_token: BasalBodyFullSnapshotToken
    object_masks: dict[int, BBoxMask]
    object_records: dict[int, object]
    last_exported_sample_id: str | None
    current_export_revision: int
    last_exported_revision: int | None
    last_exported_package_dir: Path | None
    last_exported_package_fingerprint: str | None
    token: int | None = None
    # ``(nucleus_id, record before the click-add)`` when the click-add
    # wrote that nucleus's arc-fit provenance, so undo can put it back.
    nucleus_provenance_before: tuple[int, NucleusInstanceProvenance | None] | None = None

    @property
    def nbytes(self) -> int:
        return int(
            self.mask_delta.nbytes
            + self.imported_delta.nbytes
            + sum(mask.nbytes for mask in self.object_masks.values())
        )

    @classmethod
    def from_pre_save(
        cls,
        pre: _SmartAddPreSaveState,
        *,
        updated_mask: np.ndarray,
        new_imported: np.ndarray,
        token: int | None = None,
        nucleus_provenance_before: (
            tuple[int, NucleusInstanceProvenance | None] | None
        ) = None,
    ) -> _SmartAddEditRecord:
        mask_delta = LabelDelta.from_array_diff(pre.old_mask, updated_mask)
        if pre.previous_imported_mask is None:
            previous_imported_was_none = True
            imported_prior = np.zeros(
                new_imported.shape, dtype=new_imported.dtype
            )
        else:
            previous_imported_was_none = False
            imported_prior = np.asarray(pre.previous_imported_mask)
        imported_delta = LabelDelta.from_array_diff(
            imported_prior, np.asarray(new_imported)
        )
        return cls(
            target=pre.target,
            layer=pre.layer,
            mask_delta=mask_delta,
            imported_delta=imported_delta,
            previous_imported_was_none=previous_imported_was_none,
            previous_imported_source=pre.previous_imported_source,
            mask_shape=tuple(pre.old_mask.shape),
            mask_dtype=np.dtype(pre.old_mask.dtype),
            selected_ids=pre.selected_ids,
            selected_label=pre.selected_label,
            link_full_snapshot_token=pre.link_full_snapshot_token,
            basal_body_full_snapshot_token=pre.basal_body_full_snapshot_token,
            object_masks=pre.object_masks,
            object_records=pre.object_records,
            last_exported_sample_id=pre.last_exported_sample_id,
            current_export_revision=pre.current_export_revision,
            last_exported_revision=pre.last_exported_revision,
            last_exported_package_dir=pre.last_exported_package_dir,
            last_exported_package_fingerprint=pre.last_exported_package_fingerprint,
            token=token,
            nucleus_provenance_before=nucleus_provenance_before,
        )


@dataclass(frozen=True)
class _SmartAddOverlapContext:
    target: str
    target_layer: Any
    old_mask: np.ndarray
    prediction_mask: np.ndarray
    previous_imported_mask: np.ndarray | None
    edit_record: _SmartAddPreSaveState
    row: int
    col: int
    existing_id: int
    prediction_id: int
    instance_id: int


@dataclass(frozen=True)
class _FilteredNucleusContext:
    row: int
    col: int
    raw_prediction: np.ndarray
    target_layer: Any
    target_shape: tuple[int, ...]


@dataclass(frozen=True)
class _SmartAddRunContext:
    generation: int
    target: str
    sample_id: str | None
    source_paths: tuple[str, ...]
    pixel_size_um: float | None
    channel_marker_ids: tuple[str | None, ...]
    image_layer_ids: tuple[int, ...]
    target_layer_id: int | None
    target_shape: tuple[int, ...] | None
    active_tool_label: str | None


@dataclass(frozen=True)
class _PromptComponent:
    """Full-field pixels of the prompted component nearest the click.

    ``arc_fit`` is the nucleus filter's edge-truncation record for the
    component, ``None`` when its diameter was not estimated from an arc,
    or ``_PROVENANCE_UNCHANGED`` for a cilium.
    """

    rows: np.ndarray
    cols: np.ndarray
    seed_yx: tuple[int, int]
    arc_fit: NucleusRecoveryRecord | None | object


@dataclass(frozen=True)
class _PendingSmartAddCandidate:
    target: str
    layer: Any
    instance_id: int
    imported_mask: np.ndarray
    update_imported_mask: bool
    # The object's pixels as the click proposed them, and whether the object
    # had no pixels before the click (nothing had been painted for it yet).
    proposed_pixels: np.ndarray
    proposal_is_whole_object: bool


class SmartAddClickCoordinator:
    """Coordinates click-add prediction import.

    A plain Python class: no QWidget, no QObject. Dependencies arrive
    as keyword-only constructor arguments: shared state, the napari
    viewer, section references, and callables for operations that remain
    on the widget.
    """

    def __init__(
        self,
        *,
        state: AnnotationState,
        viewer: Any,
        # Section references (typed Any, no Qt import).
        smart_add_section: Any,
        run_section: Any,
        tool_palette: Any,
        # Coordinator references.
        target_router: Any,
        mask_coordinator: Any,
        workspace_history: WorkspaceEditHistory,
        # Callable adapters for widget-level actions.
        set_layer_data_without_mask_event_refresh: Callable[[Any, Any], None],
        set_status: Callable[[str], None],
        record_workspace_edit: Callable[[str], None],
        record_selection_seed: Callable[..., None],
        record_selection_seed_for_result: Callable[..., None],
        restore_selection_seeds_from_layer: Callable[..., None],
        refresh_after_smart_add_mutation: Callable[[], None],
        refresh_tool_palette_enablement: Callable[[], None],
        refresh_palette_action_state: Callable[[], None],
        refresh_annotate_target_hint: Callable[[], None],
        schedule_working_autosave: Callable[[], None],
        get_session_workspace_root: Callable[[], Path],
        workspace_write_block: Callable[[], str | None] | None = None,
        get_active_add_session: Callable[[str], tuple[Any, int] | None] | None = None,
        show_pending_add_candidate: Callable[[str, int], None] | None = None,
    ) -> None:
        self._state = state
        self._viewer = viewer
        # Section references.
        self._smart_add_section = smart_add_section
        self._run_section = run_section
        self._tool_palette = tool_palette
        # Coordinator references.
        self._target_router = target_router
        self._mask_coordinator = mask_coordinator
        self._workspace_history = workspace_history
        # Callables.
        self._set_layer_data_without_mask_event_refresh = (
            set_layer_data_without_mask_event_refresh
        )
        self._set_status = set_status
        self._record_workspace_edit = record_workspace_edit
        self._record_selection_seed = record_selection_seed
        self._record_selection_seed_for_result = record_selection_seed_for_result
        self._restore_selection_seeds_from_layer = (
            restore_selection_seeds_from_layer
        )
        self._refresh_after_smart_add_mutation = refresh_after_smart_add_mutation
        self._refresh_tool_palette_enablement = refresh_tool_palette_enablement
        self._refresh_palette_action_state = refresh_palette_action_state
        self._refresh_annotate_target_hint = refresh_annotate_target_hint
        self._schedule_working_autosave = schedule_working_autosave
        self._get_session_workspace_root = get_session_workspace_root
        # Why nothing may be written into the workspace right now, or ``None``;
        # a click-add run writes its log there.
        self._workspace_write_block = workspace_write_block or (lambda: None)
        self._get_active_add_session = get_active_add_session
        self._show_pending_add_candidate = show_pending_add_candidate

        # ── Smart-add state ──────────────────────────────────────────
        self._smart_add_bindings: dict[int, tuple[Any, Any]] = {}
        self._smart_add_history: list[_SmartAddEditRecord] = []
        self._smart_add_history_bytes: int = 0
        self._next_smart_add_token = 0
        self._smart_add_preview_layer: Any | None = None
        self._smart_add_run_thread: Any | None = None
        self._smart_add_run_worker: SmartAddInferenceWorker | None = None
        self._smart_add_run_bridge: Any | None = None
        self._smart_add_run_context: _SmartAddRunContext | None = None
        self._smart_add_overlap_context: _SmartAddOverlapContext | None = None
        self._filtered_nucleus_context: _FilteredNucleusContext | None = None
        self._smart_add_run_generation: int = 0
        self._pending_add_candidate: _PendingSmartAddCandidate | None = None

    # ------------------------------------------------------------------
    # Convenience accessors for router methods
    # ------------------------------------------------------------------

    def clear_preview_layer_reference_if(self, layer: Any) -> None:
        if self.preview_layer_is(layer):
            self._smart_add_preview_layer = None

    def preview_layer_is(self, layer: Any) -> bool:
        preview = self._smart_add_preview_layer
        if preview is None or layer is None:
            return False
        if preview is layer:
            return True
        preview_name = getattr(preview, "name", None)
        layer_name = getattr(layer, "name", None)
        return preview_name is not None and preview_name == layer_name

    def active_smart_add_thread(self) -> Any | None:
        return self._smart_add_run_thread

    def clear_filtered_nucleus_context(self) -> None:
        self._filtered_nucleus_context = None

    def clear_overlap_context(self) -> None:
        self._smart_add_overlap_context = None

    def _target_layer_for(self, target_id: str) -> Any | None:
        return self._target_router.target_layer_for(target_id)

    def smart_add_active_layer_spec(self):
        from ciliascope_napari.shared.interaction.controller import LayerSpec

        target = getattr(self._state, "active_annotate_target", None)
        if target not in {"cilium", "nucleus"}:
            return None
        layer = self._target_layer_for(target)
        if layer is None:
            return None
        return LayerSpec(layer=layer, mode="pan_zoom")

    def _next_positive_label(self, layer: Any) -> int:
        return self._target_router.next_positive_label(layer)

    def _active_add_session_for(self, target: str) -> tuple[Any, int] | None:
        if self._get_active_add_session is None:
            return None
        return self._get_active_add_session(target)

    def _target_display_name(self, target: str | None) -> str:
        return self._target_router.target_display_name(target)

    # ------------------------------------------------------------------
    # Smart-add callbacks
    # ------------------------------------------------------------------

    def install_smart_add_callbacks(self) -> None:
        """Install the active click-add adapter on the current target mask."""
        self.uninstall_smart_add_callbacks()
        target = getattr(self._state, "active_annotate_target", None)
        if target not in {"cilium", "nucleus"}:
            return
        layer = self._target_layer_for(target)
        if layer is None:
            return
        cbs = getattr(layer, "mouse_drag_callbacks", None)
        if cbs is None:
            return
        from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only
        adapter = left_click_only(self._make_smart_add_adapter())
        cbs.append(adapter)
        self._smart_add_bindings[id(layer)] = (layer, adapter)

    def uninstall_smart_add_callbacks(self) -> None:
        for layer, adapter in tuple(self._smart_add_bindings.values()):
            cbs = getattr(layer, "mouse_drag_callbacks", None)
            if cbs is None:
                continue
            try:
                cbs.remove(adapter)
            except ValueError:
                pass
        self._smart_add_bindings.clear()

    def _make_smart_add_adapter(self) -> Callable:
        def adapter(layer, event):
            if getattr(event, "type", None) != "mouse_press":
                return
            position = getattr(event, "position", None)
            if position is None or len(position) < 2:
                return
            row = int(round(float(position[-2])))
            col = int(round(float(position[-1])))
            modifiers = tuple(getattr(event, "modifiers", ()) or ())
            self.handle_smart_add_click(
                layer,
                row=row,
                col=col,
                modifiers=modifiers,
            )

        return adapter

    # ------------------------------------------------------------------
    # Smart-add click handling
    # ------------------------------------------------------------------

    def handle_smart_add_click(
        self, layer, *, row: int, col: int, modifiers: tuple = ()
    ) -> None:
        target = getattr(self._state, "active_annotate_target", None)
        if target not in {"cilium", "nucleus"}:
            return
        active_tool_index = self._tool_palette.active_tool_index()
        if active_tool_index is None:
            return
        active_handler = self._tool_palette.handlers[active_tool_index]
        if active_handler.label != "Click-add":
            return
        self._filtered_nucleus_context = None
        target_layer = self._target_layer_for(target)
        if target_layer is None or not same_layer(layer, target_layer):
            return
        target_data = getattr(target_layer, "data", None)
        if target_data is None:
            self._smart_add_section.set_error(
                "Pick Nucleus or Cilium above to use Click."
            )
            return
        target_array = np.asarray(target_data)
        if target_array.ndim != 2:
            self._smart_add_section.set_error("Masks with several planes cannot be edited.")
            return
        if (
            row < 0
            or col < 0
            or row >= target_array.shape[0]
            or col >= target_array.shape[1]
        ):
            self._smart_add_section.set_error("Click is outside the active mask.")
            self.clear_smart_add_preview()
            return
        self.show_smart_add_preview(row=row, col=col)
        try:
            prediction = self.prediction_mask_for_target(target)
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self.clear_smart_add_preview()
            return
        if prediction is None:
            if self.smart_add_prompt_fallback_enabled():
                self._smart_add_section.set_no_prediction(target)
                self.start_smart_add_prompt_run(target=target, row=row, col=col)
            else:
                self._smart_add_section.set_no_prediction_prompt_disabled(target)
                self.clear_smart_add_preview()
            return
        prediction_array = np.asarray(prediction)
        if prediction_array.shape != target_array.shape:
            self._smart_add_section.set_error(
                "Prediction mask shape does not match the editable mask."
            )
            self.clear_smart_add_preview()
            return
        existing_id = int(target_array[row, col])
        prediction_id = int(prediction_array[row, col])
        try:
            previous_selected_label = int(
                getattr(target_layer, "selected_label", 0) or 0
            )
        except (TypeError, ValueError):
            previous_selected_label = 0
        previous_imported = self.imported_mask_for_target(target)
        if (
            target != "cilium"
            and existing_id > 0
            and prediction_id > 0
            and not _has_alt_modifier(modifiers)
        ):
            old_mask = target_array.copy()
            record = self._make_edit_record(
                target=target,
                target_layer=target_layer,
                old_mask=old_mask,
                previous_imported=previous_imported,
                previous_selected_label=previous_selected_label,
            )
            self._smart_add_overlap_context = _SmartAddOverlapContext(
                target=target,
                target_layer=target_layer,
                old_mask=old_mask,
                prediction_mask=prediction_array,
                previous_imported_mask=previous_imported,
                edit_record=record,
                row=row,
                col=col,
                existing_id=existing_id,
                prediction_id=prediction_id,
                instance_id=self._active_add_instance_id("nucleus", target_layer),
            )
            self._smart_add_section.set_overlap_choice(
                target=target,
                existing_id=existing_id,
                prediction_id=prediction_id,
            )
            return
        try:
            result = import_prediction_component(
                current_mask=target_array,
                prediction_mask=prediction_array,
                imported_mask=previous_imported,
                click_yx=(row, col),
                instance_id=self._active_add_instance_id(target, target_layer),
                overlap_policy=(
                    "import_unlabeled"
                    if _has_alt_modifier(modifiers)
                    else "share_overlap"
                ),
            )
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self.clear_smart_add_preview()
            return
        if result is None:
            suppressed_nucleus_component = False
            if target == "nucleus" and prediction_id == 0:
                raw_prediction = self._state.prediction.predicted_nucleus_mask
                if raw_prediction is not None:
                    raw_prediction_array = np.asarray(raw_prediction)
                    suppressed_nucleus_component = (
                        raw_prediction_array.shape == target_array.shape
                        and int(raw_prediction_array[row, col]) > 0
                    )
            if not suppressed_nucleus_component:
                prompt_blocker = self.smart_add_prompt_blocker(target)
                if prompt_blocker is None:
                    if self.smart_add_prompt_fallback_enabled():
                        self._smart_add_section.set_no_prediction(target)
                        self.start_smart_add_prompt_run(
                            target=target,
                            row=row,
                            col=col,
                        )
                    else:
                        self._smart_add_section.set_prompt_fallback_disabled(
                            target,
                            show_run_tab=False,
                        )
                        self.clear_smart_add_preview()
                    return
            if suppressed_nucleus_component:
                self._filtered_nucleus_context = _FilteredNucleusContext(
                    row=row,
                    col=col,
                    raw_prediction=raw_prediction_array,
                    target_layer=target_layer,
                    target_shape=target_array.shape,
                )
                self._smart_add_section.set_filtered_nucleus(
                    self._state.filter_params.nucleus_filter.min_diameter_um,
                )
            else:
                self._filtered_nucleus_context = None
                self._smart_add_section.set_no_component(target)
            self.clear_smart_add_preview()
            return
        old_mask = target_array.copy()
        record = self._make_edit_record(
            target=target,
            target_layer=target_layer,
            old_mask=old_mask,
            previous_imported=previous_imported,
            previous_selected_label=previous_selected_label,
        )
        self.save_smart_add_result(
            target=target,
            target_layer=target_layer,
            old_mask=old_mask,
            edit_record=record,
            result=result,
            seed_yx=result.seed_yx,
            arc_fit=self._arc_fit_for_prediction_label(
                target, prediction_array, result.source_label
            ),
        )

    # ------------------------------------------------------------------
    # Overlap resolution
    # ------------------------------------------------------------------

    def choose_existing_smart_add_overlap(self) -> None:
        context = self._smart_add_overlap_context
        if context is None:
            return
        if not self.smart_add_overlap_context_is_current(context):
            self._smart_add_overlap_context = None
            self.clear_smart_add_preview()
            self._smart_add_section.set_error("Overlap choice expired; click again.")
            return
        self._state.selection.select_one(context.target, context.existing_id)
        self._record_selection_seed(
            target=context.target,
            instance_id=context.existing_id,
            row=context.row,
            col=context.col,
        )
        set_selected_label(context.target_layer, context.existing_id)
        self._smart_add_overlap_context = None
        self.clear_smart_add_preview()
        self._smart_add_section.record_existing_choice(
            target=context.target,
            existing_id=context.existing_id,
        )
        # Refresh downstream UI through callables.
        self._refresh_after_smart_add_mutation()

    def choose_prediction_smart_add_overlap(self) -> None:
        context = self._smart_add_overlap_context
        if context is None:
            return
        if not self.smart_add_overlap_context_is_current(context):
            self._smart_add_overlap_context = None
            self.clear_smart_add_preview()
            self._smart_add_section.set_error("Overlap choice expired; click again.")
            return
        self._smart_add_overlap_context = None
        try:
            result = import_prediction_component(
                current_mask=context.old_mask,
                prediction_mask=context.prediction_mask,
                imported_mask=context.previous_imported_mask,
                click_yx=(context.row, context.col),
                instance_id=context.instance_id,
                overlap_policy="share_overlap",
            )
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self.clear_smart_add_preview()
            return
        if result is None:
            self._smart_add_section.set_no_component(context.target)
            self.clear_smart_add_preview()
            return
        self.save_smart_add_result(
            target=context.target,
            target_layer=context.target_layer,
            old_mask=context.old_mask,
            edit_record=context.edit_record,
            result=result,
            seed_yx=result.seed_yx,
            arc_fit=self._arc_fit_for_prediction_label(
                context.target, context.prediction_mask, result.source_label
            ),
        )

    def smart_add_overlap_context_is_current(
        self,
        context: _SmartAddOverlapContext,
    ) -> bool:
        if not same_layer(
            context.target_layer, self._target_layer_for(context.target)
        ):
            return False
        try:
            current = np.asarray(context.target_layer.data)
        except Exception:
            return False
        if current.shape != context.old_mask.shape:
            return False
        if not np.array_equal(current, context.old_mask):
            return False
        return (
            int(current[context.row, context.col]) == context.existing_id
            and int(context.prediction_mask[context.row, context.col])
            == context.prediction_id
        )

    # ------------------------------------------------------------------
    # Filtered nucleus import
    # ------------------------------------------------------------------

    def import_filtered_nucleus(self) -> None:
        ctx = self._filtered_nucleus_context
        if ctx is None:
            return
        self._filtered_nucleus_context = None
        target_layer = ctx.target_layer
        if not same_layer(target_layer, self._target_layer_for("nucleus")):
            self._smart_add_section.set_error(
                "Filtered import expired; click again."
            )
            self.clear_smart_add_preview()
            return
        target_data = getattr(target_layer, "data", None)
        if target_data is None:
            self._smart_add_section.set_error(
                "Nucleus mask layer is unavailable."
            )
            return
        target_array = np.asarray(target_data)
        if target_array.shape != ctx.target_shape:
            self._smart_add_section.set_error(
                "Mask shape changed; click again."
            )
            self.clear_smart_add_preview()
            return
        previous_imported = self.imported_mask_for_target("nucleus")
        try:
            previous_selected_label = int(
                getattr(target_layer, "selected_label", 0) or 0
            )
        except (TypeError, ValueError):
            previous_selected_label = 0
        old_mask = target_array.copy()
        try:
            result = import_prediction_component(
                current_mask=old_mask,
                prediction_mask=ctx.raw_prediction,
                imported_mask=previous_imported,
                click_yx=(ctx.row, ctx.col),
                instance_id=self._active_add_instance_id(
                    "nucleus", target_layer
                ),
                overlap_policy="import_unlabeled",
            )
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self.clear_smart_add_preview()
            return
        if result is None:
            self._smart_add_section.set_no_component("nucleus")
            self.clear_smart_add_preview()
            return
        record = self._make_edit_record(
            target="nucleus",
            target_layer=target_layer,
            old_mask=old_mask,
            previous_imported=previous_imported,
            previous_selected_label=previous_selected_label,
        )
        self.save_smart_add_result(
            target="nucleus",
            target_layer=target_layer,
            old_mask=old_mask,
            edit_record=record,
            result=result,
            seed_yx=result.seed_yx,
            # The nucleus filter rejected this component, so its diameter
            # was not estimated from an arc.
            arc_fit=None,
        )

    # ------------------------------------------------------------------
    # Prediction masks
    # ------------------------------------------------------------------

    def prediction_mask_for_target(self, target: str) -> np.ndarray | None:
        """Prediction that click-add imports from for ``target``.

        For nuclei this is the size- and edge-filtered prediction, cached in
        the prediction registry. Filling that cache leaves the nucleus
        provenance tuple alone: its records are keyed to field nucleus ids,
        and the filter's output labels are not field ids. A click-add writes
        the record for the one nucleus it adds.
        """

        if target == "nucleus":
            raw = self._state.prediction.predicted_nucleus_mask
            if raw is None:
                return None
            filtered, baseline_key = (
                self._state.prediction.filtered_nucleus_with_key()
            )
            raw_array = np.asarray(raw)
            nucleus_params = self._state.filter_params.nucleus_filter
            cache_key = PredictionRegistry.nucleus_filter_cache_key(
                raw_array,
                self._state.pixel_size.value,
                nucleus_params,
            )
            if filtered is not None:
                filtered_array = np.asarray(filtered)
                if (
                    filtered_array.shape == raw_array.shape
                    and baseline_key == cache_key
                ):
                    return filtered_array
            filtered_array = self._filter_nucleus_canvas(raw_array).labels
            self._state.prediction.record_filtered_nucleus(
                filtered_array.copy(), cache_key
            )
            return filtered_array
        return self._state.prediction.predicted_cilium_mask

    def imported_mask_for_target(self, target: str) -> np.ndarray | None:
        if target == "nucleus":
            return self._state.prediction.nucleus_imported_from_prediction_mask
        return self._state.prediction.cilium_imported_from_prediction_mask

    def set_imported_mask_for_target(
        self,
        target: str,
        mask: np.ndarray | None,
        *,
        source: ImportedPredictionSource | None | object = (
            _STAMP_CURRENT_IMPORTED_SOURCE
        ),
    ) -> None:
        if source is _STAMP_CURRENT_IMPORTED_SOURCE:
            self._state.prediction.record_imported_pixels(target, mask)
        else:
            self._state.prediction.record_imported_pixels(
                target, mask, source=source
            )

    # ------------------------------------------------------------------
    # Save / reject / undo
    # ------------------------------------------------------------------

    def save_smart_add_result(
        self,
        *,
        target: str,
        target_layer,
        old_mask: np.ndarray,
        edit_record: _SmartAddPreSaveState,
        result,
        seed_yx: tuple[int, int] | None = None,
        update_imported_mask: bool = True,
        arc_fit: NucleusRecoveryRecord | None | object = _PROVENANCE_UNCHANGED,
    ) -> None:
        updated_mask = result.updated_mask
        imported_mask = (
            result.imported_mask
            if update_imported_mask
            else _imported_mask_for_noop_history(
                edit_record.previous_imported_mask,
                shape=np.asarray(old_mask).shape,
                dtype=np.asarray(old_mask).dtype,
            )
        )
        pixel_count = int(result.pixel_count)
        if target == "nucleus":
            updated_mask, filled_count = fill_all_interior_holes_in_array(
                updated_mask,
                fill_label=result.instance_id,
            )
            if update_imported_mask and filled_count > 0:
                imported_mask, _ = fill_all_interior_holes_in_array(
                    imported_mask,
                    fill_label=result.instance_id,
                )
                pixel_count += filled_count
        session = self._active_add_session_for(target)
        if session is not None and same_layer(session[0], target_layer):
            # Discarding the session restores its prediction snapshot,
            # which removes this record again.
            self._record_click_add_nucleus_provenance(
                int(session[1]), arc_fit, nucleus_mask=updated_mask
            )
            self._stage_smart_add_candidate(
                target=target,
                target_layer=target_layer,
                updated_mask=updated_mask,
                imported_mask=imported_mask,
                instance_id=int(session[1]),
                pixel_count=pixel_count,
                seed_yx=seed_yx,
                update_imported_mask=update_imported_mask,
            )
            return
        self._set_layer_data_without_mask_event_refresh(
            target_layer,
            updated_mask,
        )
        if update_imported_mask:
            self.set_imported_mask_for_target(target, imported_mask)
        capture_overlap = getattr(
            self._mask_coordinator,
            "capture_object_overlap_from_mask_delta",
            None,
        )
        if callable(capture_overlap):
            capture_overlap(
                target=target,
                pre_edit=old_mask,
                post_edit=updated_mask,
                active_id=int(result.instance_id),
                save_records=True,
            )
        provenance_before = self._record_click_add_nucleus_provenance(
            int(result.instance_id), arc_fit, nucleus_mask=updated_mask
        )
        token = self._next_smart_add_token
        self._next_smart_add_token += 1
        history_record = _SmartAddEditRecord.from_pre_save(
            edit_record,
            updated_mask=updated_mask,
            new_imported=imported_mask,
            token=token,
            nucleus_provenance_before=provenance_before,
        )
        self._push_smart_add_record(history_record)
        self._workspace_history.record(_SMART_ADD_HISTORY_ID, token=token)
        self._state.selection.select_one(target, result.instance_id)
        self._record_selection_seed_for_result(
            target=target,
            instance_id=result.instance_id,
            mask=updated_mask,
            seed_yx=seed_yx,
        )
        set_selected_label(target_layer, result.instance_id)
        self._smart_add_section.record_success(
            target=target,
            instance_id=result.instance_id,
            pixel_count=pixel_count,
        )
        self._mask_coordinator.mark_export_affecting_mutation()
        self._schedule_working_autosave()
        self.clear_smart_add_preview()
        self._set_status(
            f"Added {self._target_display_name(target).lower()} {result.instance_id}."
        )
        self._refresh_after_smart_add_mutation()

    def _arc_fit_for_prediction_label(
        self, target: str, prediction: np.ndarray, source_label: int
    ) -> NucleusRecoveryRecord | None | object:
        """Arc-fit record for one label of the filtered nucleus prediction.

        Edge-truncation recovery reads each label's mask alone, so filtering
        a full-field canvas holding only this label gives the same record the
        whole-field filter produces for it. The record describes the whole
        prediction label, even when the click imports only part of it (the
        Alt import-unlabeled policy, or one component of a split label).
        The click-add stores it under the field id it assigns.
        """

        if target != "nucleus":
            return _PROVENANCE_UNCHANGED
        canvas = (np.asarray(prediction) == int(source_label)).astype(np.uint16)
        return next(iter(self._filter_nucleus_canvas(canvas).recovery_records), None)

    def _filter_nucleus_canvas(self, canvas: np.ndarray) -> NucleusPostprocessResult:
        """Run the nucleus filter with the sample's calibration and settings."""

        nucleus_params = self._state.filter_params.nucleus_filter
        return postprocess_nucleus_prediction_for_editing(
            canvas,
            pixel_size_um=self._state.pixel_size.value,
            min_nucleus_diameter_um=nucleus_params.min_diameter_um,
            max_nucleus_diameter_um=nucleus_params.max_diameter_um,
            recover_edge_truncated=nucleus_params.recover_edge_truncated,
            min_visible_arc_angle_deg=nucleus_params.min_visible_arc_angle_deg,
        )

    def _record_click_add_nucleus_provenance(
        self,
        nucleus_id: int,
        arc_fit: NucleusRecoveryRecord | None | object,
        *,
        nucleus_mask: np.ndarray,
    ) -> tuple[int, NucleusInstanceProvenance | None] | None:
        """Set the arc-fit provenance of one click-added nucleus.

        ``arc_fit`` comes from filtering the clicked component alone, so its
        label is local to that filter call; the record is stored under the
        field id the click-add assigned. Only that id's record changes: a
        component without an arc fit drops a stale record left by an earlier
        object under the same id, and every other nucleus keeps its record.
        ``nucleus_mask`` is the nucleus mask the clicked nucleus was written
        into; the record notes the digest of the nucleus's pixels there,
        which an edit of it changes. Returns ``(nucleus_id, previous record)`` for undo, or
        ``None`` when the caller does not manage provenance.
        """

        if arc_fit is _PROVENANCE_UNCHANGED:
            return None
        current = tuple(self._state.prediction.nucleus_instance_provenance)
        previous = next(
            (r for r in current if int(r.nucleus_id) == int(nucleus_id)), None
        )
        replacement = (
            None
            if arc_fit is None
            else NucleusInstanceProvenance(
                nucleus_id=int(nucleus_id),
                diameter_estimated_from_arc=arc_fit.diameter_estimated_from_arc,
                visible_arc_angle_deg=arc_fit.visible_arc_angle_deg,
                fitted_diameter_um=arc_fit.fitted_diameter_um,
                pixel_set_sha256=nucleus_pixel_digest(nucleus_mask, int(nucleus_id)),
            )
        )
        self._state.prediction.record_nucleus_filter_provenance(
            _nucleus_provenance_with(current, int(nucleus_id), replacement)
        )
        return int(nucleus_id), previous

    def _active_add_instance_id(self, target: str, fallback_layer: Any) -> int:
        session = self._active_add_session_for(target)
        if session is None:
            return self._next_positive_label(fallback_layer)
        return int(session[1])

    def _stage_smart_add_candidate(
        self,
        *,
        target: str,
        target_layer: Any,
        updated_mask: np.ndarray,
        imported_mask: np.ndarray,
        instance_id: int,
        pixel_count: int,
        seed_yx: tuple[int, int] | None,
        update_imported_mask: bool,
    ) -> None:
        painted_before = bool(np.any(np.asarray(target_layer.data) == int(instance_id)))
        target_layer.data = updated_mask
        self._pending_add_candidate = _PendingSmartAddCandidate(
            target=target,
            layer=target_layer,
            instance_id=int(instance_id),
            imported_mask=np.asarray(imported_mask).copy(),
            update_imported_mask=bool(update_imported_mask),
            proposed_pixels=np.asarray(updated_mask) == int(instance_id),
            proposal_is_whole_object=not painted_before,
        )
        self._state.selection.select_one(target, int(instance_id))
        self._record_selection_seed_for_result(
            target=target,
            instance_id=int(instance_id),
            mask=updated_mask,
            seed_yx=seed_yx,
        )
        set_selected_label(target_layer, instance_id)
        self.clear_smart_add_preview()
        self._smart_add_section.record_candidate(
            target=target,
            instance_id=int(instance_id),
            pixel_count=pixel_count,
        )
        if self._show_pending_add_candidate is not None:
            self._show_pending_add_candidate(target, int(instance_id))
        # The edit panel's header names it and says it is not saved; its
        # Save and Discard are beside it, so the footer adds nothing.

    def prepare_session_save(self) -> bool:
        candidate = self._pending_add_candidate
        if candidate is None:
            return True
        session = self._active_add_session_for(candidate.target)
        if (
            session is None
            or not same_layer(session[0], candidate.layer)
            or int(session[1]) != int(candidate.instance_id)
        ):
            self._pending_add_candidate = None
            return True
        if candidate.update_imported_mask:
            imported_mask = np.asarray(candidate.imported_mask).copy()
            current_mask = np.asarray(candidate.layer.data)
            if current_mask.shape == imported_mask.shape:
                imported_mask[current_mask != int(candidate.instance_id)] = 0
            self.set_imported_mask_for_target(candidate.target, imported_mask)
        self._pending_add_candidate = None
        return True

    def clear_pending_add_candidate(self) -> None:
        self._pending_add_candidate = None

    def pending_candidate_is_as_proposed(self) -> bool:
        """Whether a click-added object awaits Save or Discard exactly as proposed.

        True while the object's pixels are the ones the click produced and
        nothing was painted for it before or since. Such an object is the
        model's proposal for one click, not drawn work.
        """

        candidate = self._pending_add_candidate
        if candidate is None or not candidate.proposal_is_whole_object:
            return False
        current = np.asarray(candidate.layer.data) == int(candidate.instance_id)
        return current.shape == candidate.proposed_pixels.shape and bool(
            np.array_equal(current, candidate.proposed_pixels)
        )

    def pending_add_candidate_id(self, target: str) -> int | None:
        """The id of the click-added instance of ``target`` that awaits Save
        or Discard, or ``None``."""

        candidate = self._pending_add_candidate
        if candidate is None or candidate.target != target:
            return None
        return int(candidate.instance_id)

    def reject_last_smart_add(self) -> None:
        action = self._workspace_history.last_action()
        if action is None or action[0] != _SMART_ADD_HISTORY_ID:
            self._smart_add_section.set_error(
                "The latest edit is not a click-add import; use Undo for that edit."
            )
            self._smart_add_section.set_rejectable(self.can_reject_latest_smart_add())
            return
        self._workspace_history.undo()

    def undo_smart_add_edit(self, token: object | None = None) -> bool:
        record = self._pop_smart_add_record(self._smart_add_history, token)
        if record is None:
            self._smart_add_section.clear_last_add()
            return False
        self._smart_add_history_bytes -= int(record.nbytes)
        if self._smart_add_history_bytes < 0:
            self._smart_add_history_bytes = 0
        if not self._smart_add_record_is_live(record):
            self._smart_add_section.set_rejectable(self.can_reject_latest_smart_add())
            return False
        if record.layer is not None:
            current_layer_data = np.asarray(record.layer.data).copy()
            record.mask_delta.restore(current_layer_data)
            self._set_layer_data_without_mask_event_refresh(
                record.layer,
                current_layer_data,
            )
            set_selected_label(record.layer, record.selected_label)
            try:
                record.layer.refresh()
            except Exception:
                pass
        if record.previous_imported_was_none:
            restored_imported = np.zeros(
                record.mask_shape, dtype=record.mask_dtype
            )
        else:
            current_imported = self.imported_mask_for_target(record.target)
            if current_imported is None:
                restored_imported = np.zeros(
                    record.mask_shape, dtype=record.mask_dtype
                )
            else:
                restored_imported = np.asarray(current_imported).copy()
            record.imported_delta.restore(restored_imported)
        self.set_imported_mask_for_target(
            record.target,
            restored_imported,
            source=record.previous_imported_source,
        )
        restore_object_state(
            self._state,
            record.target,
            record.object_masks,
            record.object_records,
        )
        self._state.selection.replace_selection(
            record.target,
            tuple(record.selected_ids),
            active_instance_id=(
                int(record.selected_ids[-1]) if record.selected_ids else None
            ),
        )
        self._restore_selection_seeds_from_layer(
            target=record.target,
            layer=record.layer,
            selected_ids=tuple(record.selected_ids),
        )
        self._state.link.restore_full_snapshot(record.link_full_snapshot_token)
        self._state.basal_body.restore_full_snapshot(
            record.basal_body_full_snapshot_token
        )
        if record.nucleus_provenance_before is not None:
            nucleus_id, previous = record.nucleus_provenance_before
            self._state.prediction.record_nucleus_filter_provenance(
                _nucleus_provenance_with(
                    tuple(self._state.prediction.nucleus_instance_provenance),
                    nucleus_id,
                    previous,
                )
            )
        self._mask_coordinator.restore_package_freshness(
            sample_id=record.last_exported_sample_id,
            current_revision=record.current_export_revision,
            last_revision=record.last_exported_revision,
            package_dir=record.last_exported_package_dir,
            package_fingerprint=record.last_exported_package_fingerprint,
        )
        self._schedule_working_autosave()
        self.clear_smart_add_preview()
        self._smart_add_section.set_rejectable(self.can_reject_latest_smart_add())
        self._set_status("Click-add undone.")
        self._refresh_after_smart_add_mutation()
        return True

    def can_reject_latest_smart_add(self) -> bool:
        action = self._workspace_history.last_action()
        return (
            action is not None
            and action[0] == _SMART_ADD_HISTORY_ID
            and self.can_undo_smart_add_edit(
                self._workspace_history.last_action_token()
            )
        )

    def can_undo_smart_add_edit(self, token: object | None = None) -> bool:
        record = self._find_smart_add_record(self._smart_add_history, token)
        return record is not None and self._smart_add_record_is_live(record)

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    def show_smart_add_preview(self, *, row: int, col: int) -> None:
        point = np.asarray([[float(row), float(col)]], dtype=np.float64)
        # A preview layer removed from the layer list has already dropped
        # this reference (clear_preview_layer_reference_if), so a held layer
        # is live and its data is replaced in place.
        if self._smart_add_preview_layer is not None:
            set_sliced_layer_data(self._smart_add_preview_layer, point)
            return
        self._smart_add_preview_layer = add_points_layer(
            self._viewer,
            point,
            size=8,
            face_color=tokens.bootstrap_yellow,
            border_color=tokens.bootstrap_outline_black,
            name=_SMART_ADD_PREVIEW_LAYER_NAME,
        )

    def clear_smart_add_preview(self) -> None:
        if self._smart_add_preview_layer is None:
            return
        try:
            self._viewer.layers.remove(self._smart_add_preview_layer)
        except ValueError:
            pass
        self._smart_add_preview_layer = None

    # ------------------------------------------------------------------
    # Local prompt inference run
    # ------------------------------------------------------------------

    def start_smart_add_prompt_run(
        self, *, target: str, row: int, col: int
    ) -> None:
        if self._smart_add_run_thread is not None:
            self._smart_add_section.set_error("Local click-add is already running.")
            return
        workspace_block = self._workspace_write_block()
        if workspace_block is not None:
            self._smart_add_section.set_error(workspace_block)
            self.clear_smart_add_preview()
            return
        target_layer = self._target_layer_for(target)
        if target_layer is None:
            self._smart_add_section.set_error(
                "Pick Nucleus or Cilium above to use Click."
            )
            self.clear_smart_add_preview()
            return
        if self._state.pixel_size.value is None or self._state.pixel_size.value <= 0:
            self._smart_add_section.set_error(
                f"{pixel_size_requirement()} "
                "on the Load images tab before local click-add."
            )
            self.clear_smart_add_preview()
            return
        # A cilium found here is held to the length span set in Find objects,
        # as a cilium found there is. A nucleus run is not bounded by it, so
        # the span cannot block one.
        cilium_length_bounds = CiliumLengthBounds()
        if target == "cilium":
            try:
                cilium_length_bounds = self._state.filter_params.cilium_filter.length_bounds()
            except ValueError:
                self._smart_add_section.set_prompt_blocked(
                    "Set a max cilium length above the min cilium length in Find "
                    "objects before local click-add.",
                    show_run_tab=True,
                )
                self.clear_smart_add_preview()
                return
        try:
            crop, runner_id, spec, extra_env, runner_kwargs = self.smart_add_prompt_inputs(
                target=target, click_yx=(row, col)
            )
        except ValueError as err:
            message = refusal_or_failure("Click-add", err)
            self._smart_add_section.set_prompt_blocked(
                message,
                show_run_tab=self.smart_add_blocker_points_to_run(message),
            )
            self.clear_smart_add_preview()
            return
        self._smart_add_run_generation += 1
        generation = self._smart_add_run_generation
        context = self.capture_smart_add_run_context(
            generation=generation,
            target=target,
        )
        from qtpy.QtCore import QObject, Qt, QThread, Slot  # local import to avoid top-level Qt

        class _GuiBridge(QObject):
            def __init__(
                self,
                *,
                owner: SmartAddClickCoordinator,
                run_generation: int,
                run_target: str,
            ) -> None:
                super().__init__()
                self._owner = owner
                self._generation = run_generation
                self._target = run_target

            @Slot(object)
            def on_succeeded(self, result: object) -> None:
                self._owner.on_smart_add_prompt_succeeded(
                    result,
                    generation=self._generation,
                )

            @Slot(object, str)
            def on_failed(self, report: object, run_dir: str) -> None:
                self._owner.on_smart_add_prompt_failed(
                    report,
                    run_dir,
                    generation=self._generation,
                    target=self._target,
                )

        # The worker thread is parented to the smart-add section, like the
        # other dock worker threads. Closing the dock collects it through
        # ``active_smart_add_thread``, cancels and waits for it, and detaches
        # it from the widget tree if it is still running, so widget teardown
        # never destroys a live QThread.
        thread = QThread(self._smart_add_section)
        bridge = _GuiBridge(owner=self, run_generation=generation, run_target=target)
        bridge.moveToThread(self._smart_add_section.thread())
        worker = SmartAddInferenceWorker(
            target=target,
            crop=crop,
            runner_id=runner_id,
            pixel_size_um=float(self._state.pixel_size.value),
            instance_id=self._active_add_instance_id(target, target_layer),
            spec=spec,
            extra_env=extra_env,
            runner_kwargs=runner_kwargs,
            log_root=self._get_session_workspace_root() / "runs" / "smart-add",
            cilium_length_bounds=cilium_length_bounds,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(bridge.on_succeeded, Qt.QueuedConnection)
        worker.failed.connect(bridge.on_failed, Qt.QueuedConnection)
        worker.finished.connect(thread.quit)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(bridge.deleteLater)
        thread.finished.connect(self.clear_smart_add_run_worker)
        self._smart_add_run_thread = thread
        self._smart_add_run_worker = worker
        self._smart_add_run_bridge = bridge
        self._smart_add_run_context = context
        self._smart_add_section.set_error(
            f"No prediction is loaded for {target}; running local click-add."
        )
        thread.start()

    def smart_add_prompt_inputs(
        self,
        *,
        target: str,
        click_yx: tuple[int, int],
    ) -> tuple[
        LocalPromptCrop, str, object | None, dict[str, str], dict[str, object] | None
    ]:
        """The crop, runner and child settings one click-add prediction runs with.

        A nucleus click runs the selected nucleus model. A cilium click runs
        the selected cilium model's own runner with the cilium filters set on
        Find objects, as Find cilia does, when Click can add a cilium with that
        model (an nnU-Net pack that reads the two stains alone); any other
        model is refused with the sentence the Click tile shows.
        """
        if target == "nucleus":
            nucleus_layer = _image_layer_for_marker(
                self._state, NUCLEUS_RUNNER_BINDING.required_marker_id
            )
            if nucleus_layer is None:
                raise InputRefusal(
                    "Assign a nucleus channel before local nucleus click-add."
                )
            from ciliascope.inference.profiles.model_profile_store import (
                nucleus_dispatch_extra_env,
                nucleus_runner_id_for_profile_id,
            )

            profile_id = self._run_section.selected_nucleus_runner_id()
            if profile_id is None:
                raise InputRefusal("Choose a nucleus model before local click-add.")
            runner_id = nucleus_runner_id_for_profile_id(profile_id)
            crop = crop_around_click(
                (np.asarray(nucleus_layer.data),),
                click_yx=click_yx,
            )
            return (
                crop,
                runner_id,
                get_inference_runner(runner_id),
                nucleus_dispatch_extra_env(profile_id),
                None,
            )
        nucleus_layer = _image_layer_for_marker(
            self._state, NUCLEUS_RUNNER_BINDING.required_marker_id
        )
        cilium_layer = cilium_model_image_layer(self._state)
        if nucleus_layer is None or cilium_layer is None:
            raise InputRefusal(
                "Assign the nucleus and cilium channels on Load images to use Click."
            )
        profile = self._run_section.selected_cilium_profile()
        if profile is None:
            raise InputRefusal("Choose a cilium model on Find objects to use Click.")
        from ciliascope.inference.profiles.click_add import cilium_click_add_refusal
        from ciliascope.inference.profiles.model_profile_store import (
            cilium_runner_role_kwarg,
        )

        # The Click tile asked the same question before it enabled itself.
        refusal = cilium_click_add_refusal(profile)
        if refusal is not None:
            raise InputRefusal(refusal)
        try:
            spec = get_inference_runner(profile.runner_id)
        except KeyError:
            _LOG.error("cilium runner %s is not registered", profile.runner_id)
            raise InputRefusal(RUNNER_NOT_REGISTERED) from None
        resolved_cilium = self._state.cilium_model_channel()
        active_cilium_marker = (
            None if resolved_cilium.assignment is None else resolved_cilium.assignment.marker_id
        )
        runner_kwargs: dict[str, object] = dict(
            self._run_section.cilium_filter_overrides_for_run()
        )
        runner_kwargs.update(
            cilium_runner_role_kwarg(profile.profile_id, active_cilium_marker)
        )
        crop = crop_around_click(
            (np.asarray(nucleus_layer.data), np.asarray(cilium_layer.data)),
            click_yx=click_yx,
        )
        return (
            crop,
            profile.runner_id,
            spec,
            {CILIUM_PROFILE_ID_ENV_VAR: profile.profile_id},
            runner_kwargs,
        )

    def capture_smart_add_run_context(
        self, *, generation: int, target: str
    ) -> _SmartAddRunContext:
        layer = self._target_layer_for(target)
        active_tool = None
        if hasattr(self, "_tool_palette"):
            index = self._tool_palette.active_tool_index()
            if index is not None and index < len(self._tool_palette.handlers):
                active_tool = self._tool_palette.handlers[index].label
        shape = None if layer is None else tuple(np.asarray(layer.data).shape)
        return _SmartAddRunContext(
            generation=generation,
            target=target,
            sample_id=self._state.identity.sample_id,
            source_paths=tuple(
                str(path) for path in (self._state.identity.source_paths or ())
            ),
            pixel_size_um=(
                None
                if self._state.pixel_size.value is None
                else float(self._state.pixel_size.value)
            ),
            channel_marker_ids=self._state.channel_marker_ids,
            image_layer_ids=tuple(
                id(layer) for layer in (self._state.image_layers or ())
            ),
            target_layer_id=None if layer is None else id(layer),
            target_shape=shape,
            active_tool_label=active_tool,
        )

    def smart_add_run_context_is_current(
        self, *, generation: int, target: str
    ) -> bool:
        context = self._smart_add_run_context
        if context is None or context.generation != generation:
            return False
        current = self.capture_smart_add_run_context(
            generation=generation,
            target=target,
        )
        expected = dict(context.__dict__)
        actual = dict(current.__dict__)
        expected.pop("active_tool_label", None)
        actual.pop("active_tool_label", None)
        return expected == actual

    def on_smart_add_prompt_succeeded(
        self,
        result: SmartAddInferenceResult,
        *,
        generation: int,
    ) -> None:
        if not self.smart_add_run_context_is_current(
            generation=generation,
            target=result.target,
        ):
            return
        component = self.prompt_component_pixels(result)
        if component is None:
            if result.length_bounds is not None and result.length_bounds.dropped_anything:
                self._smart_add_section.set_prediction_outside_length_bounds(
                    result.target, result.length_bounds
                )
            else:
                self._smart_add_section.set_no_component(result.target)
            self.clear_smart_add_preview()
            return
        self.apply_smart_add_prompt_pixels(
            target=result.target,
            component_rows=component.rows,
            component_cols=component.cols,
            seed_yx=component.seed_yx,
            instance_id=result.instance_id,
            arc_fit=component.arc_fit,
        )

    def on_smart_add_prompt_failed(
        self,
        report,
        run_dir: str,
        *,
        generation: int,
        target: str,
    ) -> None:
        if not self.smart_add_run_context_is_current(
            generation=generation,
            target=target,
        ):
            return
        if hasattr(report, "failure_kind"):
            message = getattr(report, "user_message", None) or str(report)
        else:
            message = str(report)
        if run_dir:
            # The run's folder is for troubleshooting; the status line keeps
            # to one sentence.
            _LOG.info("click-add run failed; its run folder is %s", run_dir)
        self._smart_add_section.set_error(message)
        self.clear_smart_add_preview()

    def clear_smart_add_run_worker(self) -> None:
        self._smart_add_run_thread = None
        self._smart_add_run_worker = None
        self._smart_add_run_bridge = None
        self._smart_add_run_context = None

    def cancel_smart_add_run(self) -> None:
        self._smart_add_run_generation += 1
        worker = self._smart_add_run_worker
        if worker is not None:
            worker.cancel()

    def prompt_component_pixels(
        self, result: SmartAddInferenceResult
    ) -> _PromptComponent | None:
        component = select_nearest_instance_to_click(
            result.crop_labels,
            click_yx_in_crop=result.crop.click_yx_in_crop,
        )
        if component is None:
            return None
        rows, cols = np.nonzero(component)
        origin_y, origin_x = result.crop.origin_yx
        full_rows = rows.astype(np.int64, copy=False) + int(origin_y)
        full_cols = cols.astype(np.int64, copy=False) + int(origin_x)
        full_shape = result.crop.full_shape
        valid = (
            (full_rows >= 0)
            & (full_cols >= 0)
            & (full_rows < int(full_shape[0]))
            & (full_cols < int(full_shape[1]))
        )
        if not np.any(valid):
            return None
        full_rows = full_rows[valid]
        full_cols = full_cols[valid]
        arc_fit: NucleusRecoveryRecord | None | object = _PROVENANCE_UNCHANGED
        if result.target == "nucleus":
            # The nucleus filter runs on the component placed in a
            # full-field canvas. The crop is zero-padded past the image
            # border and cut by its own window, so in crop coordinates a
            # nucleus truncated by the image edge does not touch the array
            # edge and one cut by the window does; edge-truncation recovery
            # needs the real image edge.
            canvas = np.zeros(tuple(int(n) for n in full_shape), dtype=np.uint16)
            canvas[full_rows, full_cols] = 1
            filter_result = self._filter_nucleus_canvas(canvas)
            if not np.any(filter_result.labels):
                return None
            arc_fit = next(iter(filter_result.recovery_records), None)
        full_click = np.asarray(
            (
                float(result.crop.origin_yx[0])
                + float(result.crop.click_yx_in_crop[0]),
                float(result.crop.origin_yx[1])
                + float(result.crop.click_yx_in_crop[1]),
            ),
            dtype=np.float64,
        )
        seed_yx = nearest_pixel_to_point(
            full_rows, full_cols, row=full_click[0], col=full_click[1]
        )
        return _PromptComponent(
            rows=full_rows, cols=full_cols, seed_yx=seed_yx, arc_fit=arc_fit
        )

    def apply_smart_add_prompt_pixels(
        self,
        *,
        target: str,
        component_rows: np.ndarray,
        component_cols: np.ndarray,
        seed_yx: tuple[int, int],
        instance_id: int,
        arc_fit: NucleusRecoveryRecord | None | object = _PROVENANCE_UNCHANGED,
    ) -> None:
        target_layer = self._target_layer_for(target)
        if target_layer is None:
            return
        old_mask = np.asarray(target_layer.data).copy()
        try:
            previous_selected_label = int(
                getattr(target_layer, "selected_label", 0) or 0
            )
        except (TypeError, ValueError):
            previous_selected_label = 0
        previous_imported = self.imported_mask_for_target(target)
        import_mask = old_mask
        existing_session_pixels = np.zeros(old_mask.shape, dtype=bool)
        active_session = self._active_add_session_for(target)
        if (
            active_session is not None
            and same_layer(active_session[0], target_layer)
            and int(active_session[1]) == int(instance_id)
        ):
            existing_session_pixels = old_mask == int(instance_id)
            if np.any(existing_session_pixels):
                import_mask = old_mask.copy()
                import_mask[existing_session_pixels] = 0
        record = self._make_edit_record(
            target=target,
            target_layer=target_layer,
            old_mask=old_mask,
            previous_imported=previous_imported,
            previous_selected_label=previous_selected_label,
        )
        try:
            result = import_prediction_pixels(
                current_mask=import_mask,
                component_rows=component_rows,
                component_cols=component_cols,
                imported_mask=previous_imported,
                instance_id=instance_id,
                overlap_policy="share_overlap",
            )
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self.clear_smart_add_preview()
            return
        if result is None:
            self._smart_add_section.set_no_component(target)
            self.clear_smart_add_preview()
            return
        if np.any(existing_session_pixels):
            updated_mask = result.updated_mask.copy()
            updated_mask[existing_session_pixels] = int(instance_id)
            result = PredictionImportResult(
                updated_mask=updated_mask,
                imported_mask=result.imported_mask,
                instance_id=result.instance_id,
                source_label=result.source_label,
                pixel_count=result.pixel_count,
                seed_yx=result.seed_yx,
            )
        self.save_smart_add_result(
            target=target,
            target_layer=target_layer,
            old_mask=old_mask,
            edit_record=record,
            result=result,
            seed_yx=seed_yx,
            update_imported_mask=False,
            arc_fit=arc_fit,
        )

    def align_imported_prediction_masks_with_current(self) -> None:
        for target in ("nucleus", "cilium"):
            layer = self._target_layer_for(target)
            imported = self.imported_mask_for_target(target)
            if imported is None:
                continue
            if layer is None:
                self.set_imported_mask_for_target(target, None)
                continue
            source = self._state.prediction.imported_prediction_source_for(target)
            try:
                aligned = align_imported_prediction_mask(
                    imported_mask=imported,
                    current_mask=np.asarray(layer.data),
                )
            except ValueError:
                aligned = None
            preserves_on_rerun = (
                self._state.prediction.cilium_imported_from_prediction_preserves_on_rerun
            )
            self.set_imported_mask_for_target(target, aligned, source=source)
            if target == "cilium":
                # Alignment clips provenance to the canvas; it is not an import.
                self._state.prediction.set_preserves_on_rerun(
                    target, preserves_on_rerun
                )

    # ------------------------------------------------------------------
    # Smart-add local prompt prerequisites
    # ------------------------------------------------------------------

    def smart_add_prompt_blocker(self, target: str) -> str | None:
        if self._state.pixel_size.value is None or self._state.pixel_size.value <= 0:
            return (
                f"{pixel_size_requirement()} "
                "on the Load images tab before local click-add."
            )
        if target == "nucleus":
            if _image_layer_for_marker(
                self._state, NUCLEUS_RUNNER_BINDING.required_marker_id
            ) is None:
                return "Assign a nucleus channel before local nucleus click-add."
            if self._run_section.selected_nucleus_runner_id() is None:
                return "Choose a nucleus model before local click-add."
            return None
        if _image_layer_for_marker(
            self._state, NUCLEUS_RUNNER_BINDING.required_marker_id
        ) is None:
            return "Assign the nucleus and cilium channels on Load images to use Click."
        cilium_channel_refusal = cilium_model_channel_refusal(self._state.cilium_model_channel())
        if cilium_channel_refusal is not None:
            return cilium_channel_refusal
        if cilium_model_image_layer(self._state) is None:
            return "Assign the nucleus and cilium channels on Load images to use Click."
        if self._run_section.selected_cilium_profile_id() is None:
            return "Choose a cilium model on Find objects to use Click."
        return None

    def smart_add_prompt_fallback_enabled(self) -> bool:
        return self._smart_add_section.prompt_fallback_enabled()

    def smart_add_blocker_points_to_run(self, message: str) -> bool:
        lowered = message.lower()
        return "choose" in lowered and (
            "model" in lowered or "profile" in lowered
        )

    # ------------------------------------------------------------------
    # Smart-add tool activation
    # ------------------------------------------------------------------

    def activate_smart_add(self, pane: Any) -> None:
        pane.host(self._smart_add_section)
        target = getattr(self._state, "active_annotate_target", None)
        if target not in {"cilium", "nucleus"}:
            self._smart_add_section.set_error(
                "Pick Nucleus or Cilium above to use Click."
            )
            return
        layer = self._target_layer_for(target)
        if layer is None:
            self._smart_add_section.set_error(
                "Pick Nucleus or Cilium above to use Click."
            )
            return
        set_layer_mode(layer, "pan_zoom")
        set_active_layer(self._viewer, layer)
        self.install_smart_add_callbacks()
        try:
            prediction = self.prediction_mask_for_target(target)
        except ValueError as err:
            self._smart_add_section.set_error(refusal_or_failure("Click-add", err))
            self._smart_add_section.set_rejectable(self.can_reject_latest_smart_add())
            return
        if prediction is not None:
            self._smart_add_section.set_ready(target)
        else:
            blocker = self.smart_add_prompt_blocker(target)
            if blocker is None:
                if self.smart_add_prompt_fallback_enabled():
                    self._smart_add_section.set_no_prediction(target)
                else:
                    self._smart_add_section.set_no_prediction_prompt_disabled(target)
            else:
                self._smart_add_section.set_prompt_blocked(
                    blocker,
                    show_run_tab=self.smart_add_blocker_points_to_run(blocker),
                )
        self._smart_add_section.set_rejectable(self.can_reject_latest_smart_add())

    def deactivate_smart_add(self) -> None:
        """Cancel smart-add mode: uninstall callbacks, cancel run, clear preview."""
        self.cancel_smart_add_run()
        self.uninstall_smart_add_callbacks()
        self.clear_smart_add_preview()
        self._smart_add_overlap_context = None
        self._smart_add_section.clear_overlap_choice()
        self._filtered_nucleus_context = None

    def clear_histories(self) -> None:
        self._smart_add_history.clear()
        self._smart_add_history_bytes = 0
        self._next_smart_add_token = 0

    def clear_history_for_layer(self, layer: Any) -> None:
        self._smart_add_history = [
            record
            for record in self._smart_add_history
            if not same_layer(record.layer, layer)
        ]
        self._smart_add_history_bytes = sum(
            int(record.nbytes) for record in self._smart_add_history
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_edit_record(
        self,
        *,
        target: str,
        target_layer: Any,
        old_mask: np.ndarray,
        previous_imported: np.ndarray | None,
        previous_selected_label: int,
    ) -> _SmartAddPreSaveState:
        object_masks, object_records = snapshot_object_state(self._state, target)
        return _SmartAddPreSaveState(
            target=target,
            layer=target_layer,
            old_mask=old_mask,
            previous_imported_mask=(
                None
                if previous_imported is None
                else np.asarray(previous_imported).copy()
            ),
            previous_imported_source=(
                self._state.prediction.imported_prediction_source_for(target)
            ),
            selected_ids=tuple(getattr(self._state, "selected_ids", ()) or ()),
            selected_label=previous_selected_label,
            link_full_snapshot_token=self._state.link.record_full_snapshot(),
            basal_body_full_snapshot_token=(
                self._state.basal_body.record_full_snapshot()
            ),
            object_masks=object_masks,
            object_records=object_records,
            last_exported_sample_id=self._mask_coordinator.last_exported_sample_id,
            current_export_revision=self._mask_coordinator.current_export_revision,
            last_exported_revision=self._mask_coordinator.last_exported_revision,
            last_exported_package_dir=self._mask_coordinator.last_exported_package_dir,
            last_exported_package_fingerprint=(
                self._mask_coordinator.last_exported_package_fingerprint
            ),
        )

    def _push_smart_add_record(self, record: _SmartAddEditRecord) -> bool:
        """Append ``record`` to the smart-add history under the byte budget.

        Refuses a single oversized record outright (matching
        ``EditHistory.push``) so the history never advertises depth that
        has already been consumed by one dominating entry. Otherwise
        appends and evicts oldest entries until the operation-count and
        byte caps are both satisfied.
        """
        if record.nbytes > _MAX_SMART_ADD_HISTORY_BYTES:
            return False
        self._smart_add_history.append(record)
        self._smart_add_history_bytes += int(record.nbytes)
        while len(self._smart_add_history) > _MAX_SMART_ADD_HISTORY_OPS:
            evicted = self._smart_add_history.pop(0)
            self._smart_add_history_bytes -= int(evicted.nbytes)
        while self._smart_add_history_bytes > _MAX_SMART_ADD_HISTORY_BYTES:
            evicted = self._smart_add_history.pop(0)
            self._smart_add_history_bytes -= int(evicted.nbytes)
        return True

    def _smart_add_record_is_live(self, record: _SmartAddEditRecord) -> bool:
        return same_layer(record.layer, self._target_layer_for(record.target))

    @staticmethod
    def _find_smart_add_record(
        history: list[_SmartAddEditRecord],
        token: object | None,
    ) -> _SmartAddEditRecord | None:
        if not history:
            return None
        if token is None:
            return history[-1]
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        for record in reversed(history):
            if record.token == expected:
                return record
        return None

    @classmethod
    def _pop_smart_add_record(
        cls,
        history: list[_SmartAddEditRecord],
        token: object | None,
    ) -> _SmartAddEditRecord | None:
        record = cls._find_smart_add_record(history, token)
        if record is None:
            return None
        for index in range(len(history) - 1, -1, -1):
            if history[index] is record:
                return history.pop(index)
        return None
