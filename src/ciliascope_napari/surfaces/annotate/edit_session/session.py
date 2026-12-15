"""Edit session state machine for bounded mask editing.

An EditSession is a bounded interval during which the annotator
modifies mask pixels without triggering backend computation. The
session has a lifecycle:

    idle → start(mode, instance_id?) → painting → save | cancel → idle

Two modes:
- EDITING: refine an existing instance's boundary.
- ADDING: paint a new instance from scratch.
"""

from __future__ import annotations

import enum
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.label_dtype import smallest_unsigned_label_dtype
from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_selected_label,
)
from ciliascope.state.object_mask_snapshot import (
    restore_object_state,
    snapshot_object_state,
)
from ciliascope.state.registries.basal_body_registry import BasalBodySessionSnapshotToken
from ciliascope.state.registries.link_registry import LinkSessionSnapshotToken
from ciliascope.state.registries.prediction_registry import (
    PredictionSessionSnapshotToken,
)


def _arrays_equal_or_both_none(
    left: np.ndarray | None, right: np.ndarray | None
) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return bool(np.array_equal(left, right))


class EditMode(enum.Enum):
    EDITING = "editing"
    ADDING = "adding"


# A saved session stores only the pre-edit values at the changed pixel
# coordinates, so each entry scales with the edit rather than the canvas: a
# full pre-edit snapshot on a 4096-pixel canvas, under the 32-entry count
# cap, would pin roughly 1 GB of steady-state memory per field of view. The
# byte ceiling below keeps the total tractable when many small sessions
# accumulate.
_MAX_SAVED_SNAPSHOT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _SavedSessionSnapshot:
    """What undoing one saved edit session restores.

    The snapshot holds the mask pixels the session changed plus the
    relationship, geometry, and prediction state tied to them. The
    prediction token carries the imported-from-prediction masks, the
    cilium preserve-on-rerun flag, and the companion-role to model
    provenance mapping, so undoing back to one model's mask bytes also
    restores that model's provenance even if a later run used another
    model. Pixel-size calibration, filter parameters, and cohort metadata
    are deliberately left out: they describe the sample or the tuning in
    progress, not the edit, and undoing a brush stroke must not roll
    them back.
    """

    token: int
    layer: Any
    mask_shape: tuple[int, ...]
    changed_rows: np.ndarray
    changed_cols: np.ndarray
    pre_values: np.ndarray
    saved_values: np.ndarray
    link_session_snapshot_token: LinkSessionSnapshotToken
    basal_body_session_snapshot_token: BasalBodySessionSnapshotToken
    cilium_polylines: tuple[object, ...]
    nucleus_fit_points_by_id: dict[int, object]
    prediction_snapshot: PredictionSessionSnapshotToken
    affected_ids: set[int]
    target: str
    instance_id: int | None
    object_masks: dict[int, BBoxMask] = field(default_factory=dict)
    object_records: dict[int, object] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return int(
            self.changed_rows.nbytes
            + self.changed_cols.nbytes
            + self.pre_values.nbytes
            + self.saved_values.nbytes
            + sum(mask.nbytes for mask in self.object_masks.values())
        )


class EditSession:
    """Manages the lifecycle of a single mask-editing session.

    The session suppresses backend event handlers while active and
    batches all mask mutations into a single save or cancel operation.
    """

    def __init__(
        self,
        *,
        state: Any,
        selection_overlay: Any,
        workspace_history: Any,
        get_suppress_count: Callable[[], int],
        set_suppress_count: Callable[[int], None],
        on_session_saved: Callable[..., None],
        set_status: Callable[[str], None],
        disable_click_to_select: Callable[[], None] | None = None,
        enable_click_to_select: Callable[[], None] | None = None,
        capture_overlap_on_save: (
            Callable[[np.ndarray, np.ndarray, int, str], None] | None
        ) = None,
        max_saved_snapshots: int = 32,
    ) -> None:
        self._state = state
        self._selection_overlay = selection_overlay
        self._workspace_history = workspace_history
        self._get_suppress_count = get_suppress_count
        self._set_suppress_count = set_suppress_count
        self._on_session_saved = on_session_saved
        self._set_status = set_status
        self._disable_click_to_select = disable_click_to_select
        self._enable_click_to_select = enable_click_to_select
        self._capture_overlap_on_save = capture_overlap_on_save
        self._max_saved_snapshots = max(0, int(max_saved_snapshots))

        self._mode: EditMode | None = None
        self._instance_id: int | None = None
        self._target: str | None = None
        self._layer: Any | None = None
        self._snapshot: np.ndarray | None = None
        self._link_session_snapshot_token: LinkSessionSnapshotToken | None = None
        self._basal_body_session_snapshot_token: (
            BasalBodySessionSnapshotToken | None
        ) = None
        self._cilium_polylines_snapshot: tuple[object, ...] = ()
        self._nucleus_fit_points_snapshot: dict[int, object] = {}
        self._prediction_snapshot: PredictionSessionSnapshotToken | None = None
        self._saved_snapshots: list[_SavedSessionSnapshot] = []
        self._next_save_token = 0
        self._suppress_delta: int = 0
        # Next add-new id per mask layer. Keyed weakly by the layer object, so
        # an entry lives exactly as long as its layer and a new sample's layer
        # never inherits a previous layer's counter.
        self._next_label_cache: weakref.WeakKeyDictionary[Any, int] = (
            weakref.WeakKeyDictionary()
        )
        # State for the preserve_labels scoping installed during a
        # session: the captured pre-session value (restored on
        # save/cancel) and the napari event subscribers that
        # re-assert the target-specific scoped value if the user toggles the
        # dock-UI checkbox or paints with the wrong setting still
        # latched.
        self._preserve_labels_pre_session: bool | None = None
        self._preserve_labels_event_callback: Callable[[Any], None] | None = None
        self._paint_event_callback: Callable[[Any], None] | None = None

        self._HISTORY_ID = "edit_session"
        if workspace_history is not None:
            workspace_history.register(
                self._HISTORY_ID,
                undo_fn=self._undo_last_session,
                undo_receives_token=True,
                can_undo_fn=self._can_undo_last_session,
            )

    # -- Public state queries --

    @property
    def is_idle(self) -> bool:
        return self._mode is None

    @property
    def is_active(self) -> bool:
        return self._mode is not None

    @property
    def mode(self) -> EditMode | None:
        return self._mode

    @property
    def instance_id(self) -> int | None:
        return self._instance_id

    @property
    def layer(self) -> Any | None:
        return self._layer

    def has_changes(self) -> bool:
        """Whether Discard would take anything back.

        True while the layer's pixels differ from the snapshot taken when
        the session started, or a record the session restores on Discard
        (links, basal bodies, centerlines, fit points, prediction state)
        has changed since.
        """
        if not self.is_active:
            return False
        layer = self._layer
        snapshot = self._snapshot
        if layer is not None and snapshot is not None:
            current = np.asarray(layer.data)
            if current.shape != snapshot.shape or not np.array_equal(current, snapshot):
                return True
        return self._session_metadata_changed()

    def clear_history(self) -> None:
        """Drop saved snapshots that are no longer reachable by workspace undo."""
        self._saved_snapshots.clear()

    def clear_history_for_layer(self, layer: Any) -> None:
        """Drop saved snapshots tied to a removed mask layer."""
        self._saved_snapshots = [
            snapshot
            for snapshot in self._saved_snapshots
            if not same_layer(snapshot.layer, layer)
        ]

    # -- Session lifecycle --

    def start_editing(self, *, layer: Any, instance_id: int) -> None:
        """Enter EDITING mode for an existing instance.

        The layer mode is intentionally not set here. Edit selected
        starts in handle-adjustment (``pan_zoom``); the coordinator
        switches to ``paint``/``erase``/``pan_zoom`` when the annotator
        picks a palette tile.
        """
        if self.is_active:
            raise RuntimeError(
                "Cannot start a new edit session: a session is already active."
            )
        # Resolve the fallible inputs before committing any session state, so a
        # failure here leaves the session inactive and the next start retryable.
        target = self._current_target()
        snapshot = np.asarray(layer.data).copy()
        # Commit the session; from here a failure must unwind to inactive so the
        # session is never left half-started (the "already active" trap).
        self._layer = layer
        self._mode = EditMode.EDITING
        self._instance_id = instance_id
        self._target = target
        self._snapshot = snapshot
        try:
            self._capture_session_metadata_snapshot()
            layer.selected_label = instance_id
            self._scope_layer_to_active_instance(layer)
            self._increment_suppress()
            self._selection_overlay.freeze()
            self._show_in_edit_halo(layer=layer, instance_id=instance_id)
            if self._disable_click_to_select is not None:
                self._disable_click_to_select()
        except Exception:
            self._finalize_cancel()
            raise

    def start_adding(self, *, layer: Any) -> None:
        """Enter ADDING mode with the next available label."""
        if self.is_active:
            raise RuntimeError(
                "Cannot start a new edit session: a session is already active."
            )
        # Resolve the fallible inputs (label allocation, snapshot copy, dtype
        # widening) before committing any session state, so a failure here
        # leaves the session inactive and the next Add-new retryable rather than
        # half-started with the mode set.
        target = self._current_target()
        next_id = self._allocate_next_label(layer, target)
        snapshot = np.asarray(layer.data).copy()
        self._ensure_layer_can_hold_label(layer, next_id)
        # Commit the session; from here a failure must unwind to inactive.
        self._layer = layer
        self._mode = EditMode.ADDING
        self._target = target
        self._instance_id = next_id
        self._snapshot = snapshot
        try:
            self._capture_session_metadata_snapshot()
            layer.selected_label = next_id
            layer.mode = "pan_zoom"
            self._scope_layer_to_active_instance(layer)
            self._increment_suppress()
            self._selection_overlay.freeze()
            # Install the in-edit halo for the freshly allocated instance.
            # The new instance has no pixels yet, so the halo contour is
            # empty until the first stroke; attaching it here means the
            # vispy adapter (which listens to the layer paint event) draws
            # the outline the moment pixels appear, matching the
            # edit-selected path. Without this the add session shows no
            # indicator of which instance is under edit while the selection
            # outline stays frozen.
            self._show_in_edit_halo(layer=layer, instance_id=next_id)
            if self._disable_click_to_select is not None:
                self._disable_click_to_select()
        except Exception:
            self._finalize_cancel()
            raise

    def save(self) -> bool:
        """Save the current session's edits.

        Returns True when saved pixels or session-owned metadata changed the
        sample.
        """
        if not self.is_active:
            return False
        layer = self._layer
        snapshot = self._snapshot
        instance_id = self._instance_id
        mode = self._mode

        if mode == EditMode.ADDING:
            current = np.asarray(layer.data)
            if not np.any(current == instance_id):
                self._finalize_cancel()
                return False

        # From here the mask-event suppress count is lowered and the session
        # cleared on every exit. A leaked count would silence the mask-event
        # handlers, so later free-paint strokes would not be recorded, and
        # the session would stay active. The decrement runs once below; the
        # finally covers a step raising before or after it.
        decremented = False
        try:
            if mode == EditMode.ADDING:
                self._consume_label(layer)

            affected_ids = self._compute_affected_ids(snapshot, layer)
            target = self._target or self._current_target()
            object_masks_snapshot, object_records_snapshot = snapshot_object_state(
                self._state,
                target,
            )
            # Passive overlap capture for the session draw path. Sessions leave
            # preserve_labels off, so a stroke can land on another same-target
            # instance; fold that collision into per-object masks here, diffing
            # the pre-session snapshot against the committed layer. The capture
            # no-ops when nothing was displaced.
            if (
                self._target in {"nucleus", "cilium"}
                and self._capture_overlap_on_save is not None
                and affected_ids
                and instance_id is not None
                and snapshot is not None
            ):
                self._capture_overlap_on_save(
                    np.asarray(snapshot),
                    np.asarray(layer.data),
                    int(instance_id),
                    target,
                )
            metadata_changed = self._session_metadata_changed()
            if not affected_ids and metadata_changed and instance_id is not None:
                affected_ids = {int(instance_id)}
            self._restore_layer_scope(layer)
            self._decrement_suppress()
            decremented = True
            layer.mode = "pan_zoom"
            self._refresh_saved_selection(layer, instance_id, target=target)
            self._selection_overlay.thaw_and_refresh()
            if self._enable_click_to_select is not None:
                self._enable_click_to_select()
            if not affected_ids and not metadata_changed:
                return False
            changed_rows, changed_cols = self._changed_pixel_coords(snapshot, layer)
            changed_rows = np.asarray(changed_rows, dtype=np.int64)
            changed_cols = np.asarray(changed_cols, dtype=np.int64)
            pre_values = np.asarray(snapshot)[changed_rows, changed_cols].copy()
            saved_values = np.asarray(layer.data)[changed_rows, changed_cols].copy()
            token = self._next_save_token
            self._next_save_token += 1
            link_snapshot = self._link_session_snapshot_token
            if link_snapshot is None:
                raise RuntimeError("edit session missing parent-link snapshot")
            basal_body_snapshot = self._basal_body_session_snapshot_token
            if basal_body_snapshot is None:
                raise RuntimeError("edit session missing basal-body snapshot")
            self._saved_snapshots.append(
                _SavedSessionSnapshot(
                    token=token,
                    layer=layer,
                    mask_shape=tuple(snapshot.shape),
                    changed_rows=changed_rows,
                    changed_cols=changed_cols,
                    pre_values=pre_values,
                    saved_values=saved_values,
                    link_session_snapshot_token=link_snapshot,
                    basal_body_session_snapshot_token=basal_body_snapshot,
                    cilium_polylines=tuple(self._cilium_polylines_snapshot),
                    nucleus_fit_points_by_id=dict(self._nucleus_fit_points_snapshot),
                    prediction_snapshot=self._prediction_snapshot,
                    object_masks=object_masks_snapshot,
                    object_records=object_records_snapshot,
                    affected_ids=set(affected_ids),
                    target=target,
                    instance_id=instance_id,
                )
            )
            while len(self._saved_snapshots) > self._max_saved_snapshots:
                self._saved_snapshots.pop(0)
            total_bytes = sum(int(s.nbytes) for s in self._saved_snapshots)
            while (
                self._saved_snapshots
                and total_bytes > _MAX_SAVED_SNAPSHOT_BYTES
            ):
                evicted = self._saved_snapshots.pop(0)
                total_bytes -= int(evicted.nbytes)
            if self._workspace_history is not None:
                self._workspace_history.record(self._HISTORY_ID, token=token)
            self._on_session_saved(affected_ids=affected_ids, target=target)
            return True
        finally:
            if not decremented:
                self._decrement_suppress()
            self._clear_session_state()

    def cancel(self) -> None:
        """Cancel the current session and revert the mask."""
        if not self.is_active:
            return
        self._finalize_cancel()

    def auto_save_if_active(self) -> bool:
        """Auto-save an active session (tab switch, dock close).

        Strokes are already on the mask; saving runs the deferred
        backend work. Losing strokes on navigation would be surprising.
        """
        if self.is_active:
            self.save()
        return True

    # -- Internal helpers --

    def _finalize_cancel(self) -> None:
        layer = self._layer
        instance_id = self._instance_id
        mode = self._mode
        # Restore snapshot BEFORE decrementing suppress so the events.data
        # fired by the assignment are still suppressed. Guard the whole restore
        # so unwinding a session that failed before its snapshot was captured
        # does not raise over the original failure, and so a raise in any
        # restore step still returns the session to idle with the suppress
        # count balanced: a leaked count silences the mask-event handlers and
        # every later free-paint stroke is dropped and lost on next load, and a
        # session left active would be wedged with its teardown half-run.
        try:
            if layer is not None and self._snapshot is not None:
                layer.data = self._snapshot
            self._restore_active_session_metadata()
            self._restore_layer_scope(layer)
            if layer is not None:
                layer.mode = "pan_zoom"
            self._selection_overlay.thaw_and_refresh()
            if self._enable_click_to_select is not None:
                self._enable_click_to_select()
            if mode == EditMode.ADDING:
                self._release_label(layer, instance_id)
        finally:
            self._decrement_suppress()
            self._clear_session_state()

    def _clear_session_state(self) -> None:
        self._mode = None
        self._instance_id = None
        self._target = None
        self._layer = None
        self._snapshot = None
        self._link_session_snapshot_token = None
        self._basal_body_session_snapshot_token = None
        self._cilium_polylines_snapshot = ()
        self._nucleus_fit_points_snapshot = {}
        self._prediction_snapshot = None

    def _capture_session_metadata_snapshot(self) -> None:
        self._link_session_snapshot_token = self._state.link.record_session_snapshot()
        self._basal_body_session_snapshot_token = (
            self._state.basal_body.record_session_snapshot()
        )
        self._cilium_polylines_snapshot = self._snapshot_sequence(
            "cilium_polylines"
        )
        self._nucleus_fit_points_snapshot = self._snapshot_mapping(
            "nucleus_fit_points_by_id"
        )
        self._prediction_snapshot = self._state.prediction.record_session_snapshot()

    def _session_metadata_changed(self) -> bool:
        prediction_now = self._state.prediction.record_session_snapshot()
        link_now = self._state.link.record_session_snapshot()
        basal_now = self._state.basal_body.record_session_snapshot()
        return (
            self._link_session_snapshot_token != link_now
            or self._basal_body_session_snapshot_token != basal_now
            or self._cilium_polylines_snapshot
            != self._snapshot_sequence("cilium_polylines")
            or self._nucleus_fit_points_snapshot
            != self._snapshot_mapping("nucleus_fit_points_by_id")
            or not self._prediction_snapshots_equal(
                self._prediction_snapshot, prediction_now
            )
        )

    def _restore_active_session_metadata(self) -> None:
        if self._link_session_snapshot_token is not None:
            self._state.link.restore_session_snapshot(
                self._link_session_snapshot_token
            )
        if self._basal_body_session_snapshot_token is not None:
            self._state.basal_body.restore_session_snapshot(
                self._basal_body_session_snapshot_token
            )
        self._restore_sequence_attr(
            "cilium_polylines", self._cilium_polylines_snapshot
        )
        self._restore_mapping_attr(
            "nucleus_fit_points_by_id", self._nucleus_fit_points_snapshot
        )
        if self._prediction_snapshot is not None:
            self._state.prediction.restore_session_snapshot(
                self._prediction_snapshot
            )

    def _restore_saved_metadata(
        self,
        saved: _SavedSessionSnapshot,
    ) -> None:
        self._restore_sequence_attr(
            "cilium_polylines", saved.cilium_polylines
        )
        self._restore_mapping_attr(
            "nucleus_fit_points_by_id", saved.nucleus_fit_points_by_id
        )
        self._state.prediction.restore_session_snapshot(
            saved.prediction_snapshot
        )

    @staticmethod
    def _prediction_snapshots_equal(
        left: PredictionSessionSnapshotToken | None,
        right: PredictionSessionSnapshotToken,
    ) -> bool:
        if left is None:
            return False
        if (
            left.cilium_imported_from_prediction_preserves_on_rerun
            != right.cilium_imported_from_prediction_preserves_on_rerun
        ):
            return False
        if dict(left.prediction_source_model_ids) != dict(
            right.prediction_source_model_ids
        ):
            return False
        if dict(left.prediction_source_model_identities) != dict(
            right.prediction_source_model_identities
        ):
            return False
        if (
            left.nucleus_imported_from_prediction_source
            != right.nucleus_imported_from_prediction_source
        ):
            return False
        if (
            left.cilium_imported_from_prediction_source
            != right.cilium_imported_from_prediction_source
        ):
            return False
        if not _arrays_equal_or_both_none(
            left.nucleus_imported_from_prediction_mask,
            right.nucleus_imported_from_prediction_mask,
        ):
            return False
        if not _arrays_equal_or_both_none(
            left.cilium_imported_from_prediction_mask,
            right.cilium_imported_from_prediction_mask,
        ):
            return False
        return True

    def _snapshot_mapping(self, attr_name: str) -> dict[int, object]:
        value = getattr(self._state, attr_name, None)
        if not isinstance(value, Mapping):
            return {}
        return {int(key): item for key, item in value.items()}

    def _snapshot_sequence(self, attr_name: str) -> tuple[object, ...]:
        value = getattr(self._state, attr_name, None)
        if not isinstance(value, (tuple, list)):
            return ()
        return tuple(
            dict(item) if isinstance(item, Mapping) else item
            for item in value
        )

    def _restore_mapping_attr(
        self, attr_name: str, snapshot: Mapping[int, object]
    ) -> None:
        current = getattr(self._state, attr_name, None)
        if isinstance(current, dict):
            current.clear()
            current.update(dict(snapshot))
        else:
            setattr(self._state, attr_name, dict(snapshot))

    def _restore_sequence_attr(
        self, attr_name: str, snapshot: tuple[object, ...]
    ) -> None:
        setattr(self._state, attr_name, tuple(snapshot))

    def _show_in_edit_halo(self, *, layer: Any, instance_id: int | None) -> None:
        show = getattr(self._selection_overlay, "show_in_edit_halo", None)
        if show is None:
            return
        show(layer=layer, instance_id=instance_id)

    def _scope_layer_to_active_instance(self, layer: Any) -> None:
        """Scope the active layer's ``preserve_labels`` for the session
        and subscribe to events that could un-set the scoping. The
        dock-UI checkbox is user-toggleable, so we re-assert the scoped
        value on every fire of either the preserve-labels event or the
        paint event.

        Cilium and nucleus sessions scope to ``False``: passive overlap
        annotation must let a same-target stroke land on another instance's
        pixels, and the resulting collision is captured into per-object masks
        rather than refused."""

        # Capture the pre-session value if the attribute is present at
        # all; missing attribute is the only failure mode that should
        # silently degrade. Other failures (read-only proxy, type
        # check) propagate so the session does not lie about
        # protection.
        if not hasattr(layer, "preserve_labels"):
            self._preserve_labels_pre_session = None
            return
        scoped_value = self._target not in {"nucleus", "cilium"}
        self._preserve_labels_pre_session = bool(layer.preserve_labels)
        layer.preserve_labels = scoped_value

        events = getattr(layer, "events", None)
        if events is None:
            return

        def _reassert(_event: Any) -> None:
            if bool(getattr(layer, "preserve_labels", not scoped_value)) != scoped_value:
                layer.preserve_labels = scoped_value

        self._preserve_labels_event_callback = _reassert
        self._paint_event_callback = _reassert
        preserve_event = getattr(events, "preserve_labels", None)
        paint_event = getattr(events, "paint", None)
        if preserve_event is not None and hasattr(preserve_event, "connect"):
            preserve_event.connect(self._preserve_labels_event_callback)
        else:
            self._preserve_labels_event_callback = None
        if paint_event is not None and hasattr(paint_event, "connect"):
            paint_event.connect(self._paint_event_callback)
        else:
            self._paint_event_callback = None

    def _restore_layer_scope(self, layer: Any) -> None:
        """Disconnect the re-assert subscribers and restore the
        annotator's pre-session ``preserve_labels`` value."""

        events = getattr(layer, "events", None) if layer is not None else None
        if events is not None:
            preserve_event = getattr(events, "preserve_labels", None)
            paint_event = getattr(events, "paint", None)
            if (
                preserve_event is not None
                and hasattr(preserve_event, "disconnect")
                and self._preserve_labels_event_callback is not None
            ):
                try:
                    preserve_event.disconnect(self._preserve_labels_event_callback)
                except Exception:
                    pass
            if (
                paint_event is not None
                and hasattr(paint_event, "disconnect")
                and self._paint_event_callback is not None
            ):
                try:
                    paint_event.disconnect(self._paint_event_callback)
                except Exception:
                    pass
        self._preserve_labels_event_callback = None
        self._paint_event_callback = None
        if (
            self._preserve_labels_pre_session is not None
            and layer is not None
        ):
            try:
                layer.preserve_labels = bool(self._preserve_labels_pre_session)
            except Exception:
                pass
        self._preserve_labels_pre_session = None

    def _increment_suppress(self) -> None:
        current = self._get_suppress_count()
        self._set_suppress_count(current + 1)
        self._suppress_delta += 1

    def _decrement_suppress(self) -> None:
        if self._suppress_delta > 0:
            current = self._get_suppress_count()
            self._set_suppress_count(current - 1)
            self._suppress_delta -= 1

    def _allocate_next_label(self, layer: Any, target: str) -> int:
        """Return a fresh id for a new instance on ``layer``.

        Ids are never handed out twice on the same layer. Erasing an
        instance leaves its per-id records (arc-fit provenance, parent
        links, basal-body assignments) in state so an undo can restore
        them; a new instance under that id would inherit them. The counter
        therefore only moves up while the layer lives, and never falls
        below one above every live instance, read from the label raster
        and from the object masks (an instance whose pixels are all
        claimed by lower ids is absent from the raster but owns its id).
        A new sample loads into a new layer, so its counter starts from
        that sample's own instances.
        """

        data = np.asarray(layer.data)
        raster_max = int(data.max()) if data.size > 0 else 0
        object_ids = (int(value) for value in self._state.object_mask_ids(target))
        live_next_id = max(raster_max, *object_ids, 0) + 1
        cached = self._next_label_cache.get(layer)
        next_id = live_next_id if cached is None else max(cached, live_next_id)
        self._next_label_cache[layer] = next_id
        return next_id

    def _ensure_layer_can_hold_label(self, layer: Any, label_id: int) -> None:
        data = np.asarray(layer.data)
        dtype = smallest_unsigned_label_dtype(int(label_id), fallback_dtype=data.dtype)
        if dtype != data.dtype:
            layer.data = data.astype(dtype, copy=True)

    def _release_label(self, layer: Any, label_id: int) -> None:
        """On cancelled add, the label ID can be reused."""
        if layer in self._next_label_cache:
            self._next_label_cache[layer] = int(label_id)

    def _consume_label(self, layer: Any) -> None:
        """After successful add save, advance the next-label counter."""
        cached = self._next_label_cache.get(layer)
        if cached is not None:
            self._next_label_cache[layer] = cached + 1

    def _refresh_saved_selection(
        self, layer: Any, instance_id: int | None, *, target: str | None = None
    ) -> None:
        if instance_id is None or int(instance_id) <= 0:
            return
        if target not in {"cilium", "nucleus"}:
            raise RuntimeError(
                "Saved edit selection refresh requires a target chosen in Masks."
            )
        active_target = getattr(self._state, "active_annotate_target", None)
        target_is_active = active_target not in {"cilium", "nucleus"} or active_target == target
        array = np.asarray(layer.data)
        rows, cols = np.nonzero(array == int(instance_id))
        if rows.size == 0:
            if target_is_active:
                self._state.selection.remove_one(target, int(instance_id))
            self._state.selection.clear_seeds_for_ids(target, (int(instance_id),))
            if int(getattr(layer, "selected_label", 0)) == int(instance_id):
                set_selected_label(layer, 0)
            return
        if target_is_active:
            self._state.selection.select_one(target, int(instance_id))
        set_selected_label(layer, int(instance_id))
        self._state.selection.record_seed(target, int(instance_id), int(rows[0]), int(cols[0]))

    def _undo_last_session(self, token: object | None = None) -> bool:
        """Revert the most recently saved session."""
        saved = self._resolve_saved_snapshot(token)
        if saved is None:
            return False
        layer = saved.layer
        if self._target_layer(saved.target) is not layer:
            self._discard_saved_snapshot(saved.token)
            return False
        current_mask = np.asarray(layer.data)
        if tuple(current_mask.shape) != saved.mask_shape:
            self._discard_saved_snapshot(saved.token)
            return False
        current_values = current_mask[saved.changed_rows, saved.changed_cols]
        if not np.array_equal(current_values, saved.saved_values):
            self._discard_saved_snapshot(saved.token)
            return False
        self._saved_snapshots.pop()
        current = self._get_suppress_count()
        self._set_suppress_count(current + 1)
        try:
            current_mask[saved.changed_rows, saved.changed_cols] = (
                saved.pre_values
            )
            self._state.invalidate_label_cache(saved.target)
            layer.refresh()
            self._restore_saved_relationships(saved)
            self._restore_saved_metadata(saved)
            restore_object_state(
                self._state,
                saved.target,
                saved.object_masks,
                saved.object_records,
            )
            self._refresh_saved_selection(
                layer,
                saved.instance_id,
                target=saved.target,
            )
            self._selection_overlay.thaw_and_refresh()
        finally:
            # Always lower the suppress count, even if a restore step
            # raises. A leaked count silences the mask-event handlers, so
            # every later free-paint stroke is dropped and lost on next load.
            self._set_suppress_count(current)
        self._on_session_saved(
            affected_ids=saved.affected_ids,
            target=saved.target,
            restore_relationships=True,
        )
        return True

    def _can_undo_last_session(self, token: object | None = None) -> bool:
        saved = self._find_saved_snapshot(token)
        if saved is None:
            return False
        layer = saved.layer
        if self._target_layer(saved.target) is not layer:
            return False
        current_mask = np.asarray(layer.data)
        if tuple(current_mask.shape) != saved.mask_shape:
            return False
        current_values = current_mask[saved.changed_rows, saved.changed_cols]
        return bool(np.array_equal(current_values, saved.saved_values))

    def _resolve_saved_snapshot(
        self, token: object | None
    ) -> _SavedSessionSnapshot | None:
        if not self._saved_snapshots:
            return None
        saved = self._saved_snapshots[-1]
        if token is None:
            return saved
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        if saved.token != expected:
            return None
        return saved

    def _find_saved_snapshot(
        self, token: object | None
    ) -> _SavedSessionSnapshot | None:
        if token is None:
            return self._resolve_saved_snapshot(None)
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        for saved in reversed(self._saved_snapshots):
            if saved.token == expected:
                return saved
        return None

    def _discard_saved_snapshot(self, token: int) -> None:
        for index in range(len(self._saved_snapshots) - 1, -1, -1):
            if self._saved_snapshots[index].token == token:
                del self._saved_snapshots[index]
                return

    def _restore_saved_relationships(
        self,
        saved: _SavedSessionSnapshot,
    ) -> None:
        affected_ids = {int(value) for value in saved.affected_ids}
        cilium_ids = self._current_label_ids_for_target("cilium")
        if saved.target == "nucleus":
            self._state.link.purge_for_parent_nuclei(affected_ids)
            snapshot_links = saved.link_session_snapshot_token.parent_links
            for key, link in snapshot_links.items():
                parent_id = getattr(link, "parent_nucleus_id", None)
                if parent_id not in affected_ids:
                    continue
                if self._label_exists(int(key), cilium_ids):
                    self._state.link.set_link(int(key), link)
        else:
            # A cilium edit can shift the bootstrap classification for
            # any cilium whose nearest-nucleus pairing depends on the
            # changed geometry, not only the cilia whose masks were
            # painted. Restoring only ``affected_ids`` would leave the
            # cross-cilium predictions frozen at their post-save value,
            # an unreachable state under any forward operation. Replace
            # the whole link map with the pre-edit snapshot so undo
            # lands in a coherent state.
            self._state.link.restore_session_snapshot(
                saved.link_session_snapshot_token
            )
        if saved.target == "cilium":
            # ``cilium_ids`` is None when no layer resolves for the target, so
            # liveness is undeterminable. That must not gate the restore: the
            # link branch above treats None as "restore everything" via
            # ``_label_exists``, and an empty set here would mean the opposite,
            # silently dropping every basal record the undo should return.
            live_cilium_ids = (
                set(affected_ids) if cilium_ids is None else cilium_ids
            )
            self._state.basal_body.restore_session_snapshot_for_cilium_ids(
                saved.basal_body_session_snapshot_token,
                affected_ids,
                live_cilium_ids,
            )

    def _current_label_ids_for_target(self, target: str) -> set[int] | None:
        return self._state.live_instance_ids(target)

    @staticmethod
    def _label_exists(label_id: int, label_ids: set[int] | None) -> bool:
        return label_ids is None or int(label_id) in label_ids

    @staticmethod
    def _compute_affected_ids(
        snapshot: np.ndarray, layer: Any
    ) -> set[int]:
        current = np.asarray(layer.data)
        if snapshot.shape != current.shape:
            old_ids = set(int(x) for x in np.unique(snapshot))
            new_ids = set(int(x) for x in np.unique(current))
            return (old_ids | new_ids) - {0}
        diff_mask = snapshot != current
        if not np.any(diff_mask):
            return set()
        old_labels = set(int(x) for x in np.unique(snapshot[diff_mask]))
        new_labels = set(int(x) for x in np.unique(current[diff_mask]))
        return (old_labels | new_labels) - {0}

    @staticmethod
    def _changed_pixel_coords(
        snapshot: np.ndarray,
        layer: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        current = np.asarray(layer.data)
        if snapshot.shape != current.shape:
            return np.nonzero(np.ones_like(snapshot, dtype=bool))
        return np.where(snapshot != current)

    def _current_target(self) -> str:
        target = getattr(self._state, "active_annotate_target", None)
        if target in {"cilium", "nucleus"}:
            return target
        raise RuntimeError("Edit session requires a target chosen in Masks.")

    def _target_layer(self, target: str):
        """Resolve the layer an edit of ``target`` writes to.

        This answers an identity question (is the layer a saved snapshot was
        taken from still the one an edit would write to) and its callers
        compare the result against the snapshot's own layer before reverting.
        It is deliberately not the resolver for which instances exist: that is
        ``AnnotationState.live_instance_ids``, which unions the object masks and
        reports ``None`` when liveness cannot be determined. Undo must keep
        reverting a snapshot whose layer is unchanged even in states where
        liveness is undeterminable, so the two questions resolve separately.
        """
        layers = getattr(self._state, "layers", None)
        if target == "nucleus":
            nucleus_layer = getattr(layers, "nucleus_mask_layer", None)
            if nucleus_layer is not None:
                return nucleus_layer
            schema = getattr(self._state, "schema", None)
            if getattr(schema, "schema_id", None) == NUCLEUS_INSTANCE.schema_id:
                return getattr(layers, "mask_layer", None)
            return None
        return getattr(layers, "mask_layer", None)
