"""Brush edit recording with burst accumulation and undo.

Burst accumulation coalesces rapid brush strokes into a single undo entry;
the snapshot/delta pair gives per-pixel undo of painted mask edits together
with the relationship state they affect (parent links and basal-body
annotations).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ciliascope.data.labels import foreground_labels
from ciliascope_napari.shared.editing_tools.history_ids import (
    BRUSH_CILIUM_HISTORY_ID,
    BRUSH_NUCLEUS_HISTORY_ID,
)
from ciliascope.state.registries.basal_body_registry import BasalBodySessionSnapshotToken
from ciliascope.state.registries.link_registry import LinkSessionSnapshotToken
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope.state.edit_history import AnnotationEditDelta, EditHistory, LabelDelta
from ciliascope.state.workspace_history import WorkspaceEditHistory

_BRUSH_CILIUM_HISTORY_ID = BRUSH_CILIUM_HISTORY_ID
_BRUSH_NUCLEUS_HISTORY_ID = BRUSH_NUCLEUS_HISTORY_ID


@dataclass(frozen=True)
class _BrushUndoEntry:
    token: int
    target: str
    layer: Any


@dataclass(frozen=True)
class _ObjectStateSnapshot:
    target: str
    masks: dict[int, object]
    records: dict[int, object]


class BrushEditRecorder:
    """Records brush edits with burst accumulation and per-target undo.

    During a brush stroke burst, individual paint events are accumulated
    into a single ``AnnotationEditDelta`` that can be undone atomically.
    The burst coalesces until the MaskEventCoordinator fires the burst-end
    callback, at which point the accumulated delta is finalized.
    """

    def __init__(
        self,
        *,
        state: AnnotationState,
        workspace_history: WorkspaceEditHistory,
        get_target_layer: Callable[[str], Any | None],
        on_annotation_mutated: Callable[[], None],
        set_status: Callable[[str], None],
        refresh_linking: Callable[[], None],
        refresh_basal_body: Callable[[], None],
        snapshot_mask: Callable[[str], None],
        on_workspace_edit_recorded: Callable[[], None] | None = None,
    ) -> None:
        self._state = state
        self._workspace_history = workspace_history
        self._get_target_layer = get_target_layer
        self._on_annotation_mutated = on_annotation_mutated
        self._set_status = set_status
        self._refresh_linking = refresh_linking
        self._refresh_basal_body = refresh_basal_body
        self._snapshot_mask = snapshot_mask
        self._on_workspace_edit_recorded = on_workspace_edit_recorded
        self.histories: dict[str, EditHistory] = {
            "cilium": EditHistory(max_ops=32),
            "nucleus": EditHistory(max_ops=32),
        }
        self._snapshots: dict[str, np.ndarray | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._snapshot_layers: dict[str, Any | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._burst_snapshots: dict[str, np.ndarray | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._burst_layers: dict[str, Any | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._burst_link_session_tokens: dict[str, LinkSessionSnapshotToken | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._burst_basal_session_tokens: dict[str, BasalBodySessionSnapshotToken | None] = {
            "cilium": None,
            "nucleus": None,
        }
        self._burst_basal_before: dict[str, dict[int, object]] = {
            "cilium": {},
            "nucleus": {},
        }
        self._burst_recorded: dict[str, bool] = {
            "cilium": False,
            "nucleus": False,
        }
        self._burst_rows: dict[str, list[np.ndarray]] = {
            "cilium": [],
            "nucleus": [],
        }
        self._burst_cols: dict[str, list[np.ndarray]] = {
            "cilium": [],
            "nucleus": [],
        }
        self._burst_prior: dict[str, list[np.ndarray]] = {
            "cilium": [],
            "nucleus": [],
        }
        self._undo_entries: list[_BrushUndoEntry] = []
        self._object_undo_snapshots: dict[int, _ObjectStateSnapshot] = {}
        self._next_undo_token = 0
        # A whole-layer write announced by ``begin_layer_replacement`` and
        # not yet finished, by target: the layer, its mask before, and as
        # they were before it the link session token, the basal-body
        # session token (cilium target only), the object state, the
        # prediction state and the stored cilium
        # centerlines.
        self._replacements: dict[
            str,
            tuple[Any, np.ndarray, Any, Any, _ObjectStateSnapshot, Any, tuple],
        ] = {}
        # For an undo step that is a whole-layer write: the prediction state
        # and the centerlines before it, by undo token. Undo gives
        # them back with the mask, so the image is as it was before the run.
        self._replacement_extras: dict[int, tuple[Any, tuple]] = {}
        # Set when a whole-layer write was recorded as an undo step, until the
        # automatic link run that write causes asks for it: that run's link
        # changes belong to the same step (its undo restores the links as
        # they were before the write), so the run records no step of its own.
        self._link_run_folds_into_replacement = False
        # Told, once the folded link run has run, which cilia's link records
        # it changed; set by a step that gives back only those links.
        self._folded_link_run_listener: Callable[[frozenset[int]], None] | None = None

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def capture_brush_snapshot(
        self, target: str, *, also_snapshot_mask: bool = True
    ) -> None:
        """Arm the brush-undo baseline for ``target``'s layer.

        ``also_snapshot_mask`` additionally refreshes the coordinator's
        relationship-invalidation baseline. Arming on a layer swap passes
        ``False`` so the first edit after a load still fully invalidates
        relationships (no baseline to bound against) rather than diffing
        against the freshly loaded mask.
        """
        self.clear_brush_burst(target)
        layer = self._get_target_layer(target)
        if layer is None:
            self._snapshots[target] = None
            self._snapshot_layers[target] = None
            return
        data = getattr(layer, "data", None)
        if data is None:
            self._snapshots[target] = None
            self._snapshot_layers[target] = None
            return
        self._snapshots[target] = np.asarray(data).copy()
        self._snapshot_layers[target] = layer
        if also_snapshot_mask:
            self._snapshot_mask(target)

    # ------------------------------------------------------------------
    # Whole-layer replacement (an applied prediction)
    # ------------------------------------------------------------------

    def begin_layer_replacement(self, target: str) -> None:
        """Note the mask and records of ``target`` before its layer is written whole.

        An applied prediction replaces the layer's data and, with it,
        clears or keeps link and basal-body records. Paired with
        :meth:`finish_layer_replacement`, the write and those record changes
        become one brush undo step that gives back the mask and the
        records as they were.
        """

        layer = self._get_target_layer(target)
        if layer is None or getattr(layer, "data", None) is None:
            self._replacements.pop(target, None)
            return
        self._replacements[target] = (
            layer,
            np.asarray(layer.data).copy(),
            self._state.link.record_session_snapshot(),
            self._state.basal_body.record_session_snapshot() if target == "cilium" else None,
            self.snapshot_object_state(target),
            self._state.prediction.record_full_snapshot(),
            tuple(self._state.cilium_polylines),
        )

    def finish_layer_replacement(self, target: str) -> None:
        """Record the whole-layer write noted by :meth:`begin_layer_replacement` as one undo step."""

        pending = self._replacements.pop(target, None)
        if pending is None:
            return
        (
            layer,
            previous,
            link_token,
            basal_token,
            object_snapshot,
            prediction_snapshot,
            centerlines,
        ) = pending
        if not same_layer(layer, self._get_target_layer(target)):
            return
        current = np.asarray(layer.data)
        if current.shape != previous.shape:
            return
        changed = np.where(previous != current)
        # A run can write basal-body records for cilia whose pixels it did
        # not change (predicted base points on kept objects, or a re-run that
        # left the mask exactly as it was); those records are given back on
        # undo too, and a run that changed records but no pixel is still a
        # step of its own.
        basal_changed: frozenset[int] = frozenset()
        if target == "cilium" and basal_token is not None:
            before_basal = basal_token.annotations
            after_basal = self._state.basal_body.annotations
            basal_changed = frozenset(
                int(cilium_id)
                for cilium_id in set(before_basal) | set(after_basal)
                if before_basal.get(cilium_id) != after_basal.get(cilium_id)
            )
        if changed[0].size == 0 and not basal_changed:
            return
        history_id = _BRUSH_CILIUM_HISTORY_ID if target == "cilium" else _BRUSH_NUCLEUS_HISTORY_ID
        relationship_ids = None
        if target == "cilium":
            relationship_ids = (
                foreground_labels(previous[changed])
                | foreground_labels(current[changed])
                | basal_changed
            )
        delta = AnnotationEditDelta(
            label_delta=LabelDelta.from_pixel_change(previous, changed),
            link_session_token=link_token,
            basal_body_session_token=basal_token,
            relationship_cilium_ids=relationship_ids,
        )
        self.clear_brush_burst(target)
        if self._push_brush_delta(
            target, layer, delta, history_id, object_snapshot=object_snapshot
        ):
            self._replacement_extras[self._undo_entries[-1].token] = (
                prediction_snapshot,
                centerlines,
            )
            self._link_run_folds_into_replacement = True
            # A replacement step gives back every link from before the write.
            self._folded_link_run_listener = None
        self.capture_brush_snapshot(target)

    def fold_next_link_run(
        self, on_links_proposed: Callable[[frozenset[int]], None] | None = None
    ) -> None:
        """Let the automatic link run about to happen record no undo step.

        Asked for when a run's own records already form one step (the base
        points a run placed while creating the cilium mask), so the run is
        undone in one step. ``on_links_proposed`` is told which cilia's link
        records that link run changed, so the step gives back those and no
        other.
        """

        self._link_run_folds_into_replacement = True
        self._folded_link_run_listener = on_links_proposed

    def links_proposed_by_folded_run(self, cilium_ids: frozenset[int]) -> None:
        """Report the cilia whose link records the folded link run changed."""

        listener = self._folded_link_run_listener
        self._folded_link_run_listener = None
        if listener is not None:
            listener(cilium_ids)

    def take_link_run_fold(self) -> bool:
        """Whether the automatic link run about to happen follows a recorded whole-layer write.

        Asked once by that run: when true, the run records no undo step of
        its own, because undoing the write already gives back the links,
        basal bodies from before it. The answer is
        cleared on reading.
        """

        folds = self._link_run_folds_into_replacement
        self._link_run_folds_into_replacement = False
        return folds

    # ------------------------------------------------------------------
    # Record
    # ------------------------------------------------------------------

    def snapshot_object_state(self, target: str) -> _ObjectStateSnapshot:
        object_masks, object_records = self._object_state_for_target(target)
        return _ObjectStateSnapshot(
            target=target,
            masks=dict(object_masks),
            records=dict(object_records),
        )

    def record_brush_edit(
        self,
        target: str,
        *,
        event=None,
        object_snapshot: _ObjectStateSnapshot | None = None,
    ) -> None:
        layer = self._get_target_layer(target)
        if layer is None:
            self._snapshots[target] = None
            self._snapshot_layers[target] = None
            self.clear_brush_burst(target)
            return
        current = np.asarray(layer.data)
        if self._record_brush_edit_from_event(
            target, event, current, layer, object_snapshot=object_snapshot
        ):
            return
        previous = self._burst_snapshots.get(target)
        if not same_layer(self._burst_layers.get(target), layer):
            previous = None
            self.clear_brush_burst(target)
        if previous is None or previous.shape != current.shape:
            previous = self._snapshots.get(target)
            if (
                previous is not None
                and previous.shape == current.shape
                and same_layer(self._snapshot_layers.get(target), layer)
            ):
                self._burst_snapshots[target] = previous.copy()
                self._burst_layers[target] = layer
                self._burst_link_session_tokens[target] = self._state.link.record_session_snapshot()
                if target == "cilium":
                    self._burst_basal_session_tokens[target] = (
                        self._state.basal_body.record_session_snapshot()
                    )
                    self._burst_basal_before[target] = dict(self._state.basal_body.annotations)
                else:
                    self._burst_basal_session_tokens[target] = None
                    self._burst_basal_before[target] = {}
                self._burst_recorded[target] = False
            else:
                self.clear_brush_burst(target)
        previous = self._burst_snapshots.get(target)
        if previous is None or previous.shape != current.shape:
            self._snapshots[target] = current.copy()
            return
        changed = np.where(previous != current)
        if changed[0].size == 0:
            self._snapshots[target] = current.copy()
            return
        history_id = _BRUSH_CILIUM_HISTORY_ID if target == "cilium" else _BRUSH_NUCLEUS_HISTORY_ID
        delta = AnnotationEditDelta(
            label_delta=LabelDelta.from_pixel_change(previous, changed),
            link_session_token=self._burst_link_session_tokens[target],
            basal_body_session_token=self._burst_basal_session_tokens[target],
            relationship_cilium_ids=(
                foreground_labels(previous[changed]) | foreground_labels(current[changed])
                if target == "cilium"
                else None
            ),
        )
        if self._burst_recorded[target]:
            self.histories[target].replace_last(delta)
        elif self._push_brush_delta(
            target,
            layer,
            delta,
            history_id,
            object_snapshot=object_snapshot,
        ):
            self._burst_recorded[target] = True
        self._snapshots[target] = current.copy()
        self._snapshot_layers[target] = layer

    def _record_brush_edit_from_event(
        self,
        target: str,
        event,
        current: np.ndarray,
        layer,
        *,
        object_snapshot: _ObjectStateSnapshot | None = None,
    ) -> bool:
        value = getattr(event, "value", None)
        atoms = self._brush_event_atoms(value)
        if not atoms:
            return False
        rows_parts: list[np.ndarray] = []
        cols_parts: list[np.ndarray] = []
        prior_parts: list[np.ndarray] = []
        for indices, prior_values, _next_values in atoms:
            coords = self._brush_event_2d_coords(indices, current.ndim)
            if coords is None:
                return False
            rows, cols = coords
            prior = np.asarray(prior_values).reshape(-1)
            if rows.shape != cols.shape or rows.shape != prior.shape:
                return False
            if rows.size == 0:
                continue
            rows_parts.append(rows)
            cols_parts.append(cols)
            prior_parts.append(prior)
        if not rows_parts:
            return True
        if not same_layer(self._burst_layers.get(target), layer):
            self.clear_brush_burst(target)
        self._burst_layers[target] = layer
        if not self._burst_recorded[target]:
            self._burst_link_session_tokens[target] = self._state.link.record_session_snapshot()
            if target == "cilium":
                self._burst_basal_session_tokens[target] = (
                    self._state.basal_body.record_session_snapshot()
                )
                self._burst_basal_before[target] = dict(self._state.basal_body.annotations)
            else:
                self._burst_basal_session_tokens[target] = None
                self._burst_basal_before[target] = {}
        self._burst_rows[target].extend(rows_parts)
        self._burst_cols[target].extend(cols_parts)
        self._burst_prior[target].extend(prior_parts)
        delta = self._brush_event_delta(target, current=current)
        if delta is None:
            return True
        history_id = _BRUSH_CILIUM_HISTORY_ID if target == "cilium" else _BRUSH_NUCLEUS_HISTORY_ID
        if self._burst_recorded[target]:
            self.histories[target].replace_last(delta)
        elif self._push_brush_delta(
            target,
            layer,
            delta,
            history_id,
            object_snapshot=object_snapshot,
        ):
            self._burst_recorded[target] = True
        return True

    # ------------------------------------------------------------------
    # Event parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _brush_event_atoms(value) -> tuple[tuple[object, object, object], ...]:
        if not isinstance(value, list):
            return ()
        atoms: list[tuple[object, object, object]] = []
        for atom in value:
            if not isinstance(atom, tuple) or len(atom) != 3:
                return ()
            atoms.append(atom)
        return tuple(atoms)

    @staticmethod
    def _brush_event_2d_coords(indices, ndim: int) -> tuple[np.ndarray, np.ndarray] | None:
        if not isinstance(indices, tuple) or len(indices) != ndim:
            return None
        row_axis = ndim - 2
        col_axis = ndim - 1
        rows = np.asarray(indices[row_axis], dtype=np.int64).reshape(-1)
        cols = np.asarray(indices[col_axis], dtype=np.int64).reshape(-1)
        return rows, cols

    def _brush_event_delta(
        self,
        target: str,
        *,
        current: np.ndarray,
    ) -> AnnotationEditDelta | None:
        if not self._burst_rows[target]:
            return None
        rows = np.concatenate(self._burst_rows[target])
        cols = np.concatenate(self._burst_cols[target])
        prior = np.concatenate(self._burst_prior[target])
        return AnnotationEditDelta(
            label_delta=LabelDelta.from_prior_values((rows, cols), prior),
            link_session_token=self._burst_link_session_tokens[target],
            basal_body_session_token=self._burst_basal_session_tokens[target],
            relationship_cilium_ids=(
                foreground_labels(prior) | foreground_labels(current[rows, cols])
                if target == "cilium"
                else None
            ),
        )

    # ------------------------------------------------------------------
    # Undo
    # ------------------------------------------------------------------

    def undo_brush_edit(
        self,
        target: str,
        token: object | None = None,
    ) -> bool:
        entry = self._resolve_undo_entry(target, token)
        if entry is None:
            return False
        layer = self._get_target_layer(target)
        if layer is None:
            self._discard_undo_entry(entry.token)
            return False
        if not same_layer(entry.layer, layer):
            self._discard_undo_entry(entry.token)
            return False
        history = self.histories[target]
        if history.depth() == 0:
            self._discard_undo_entry(entry.token, discard_delta=False)
            return False
        history.undo(
            layer.data,
            state=self._state,
        )
        self._restore_object_undo_snapshot(entry.token)
        extras = self._replacement_extras.pop(entry.token, None)
        if extras is not None:
            prediction_snapshot, centerlines = extras
            self._state.prediction.restore_full_snapshot(prediction_snapshot)
            self._state.cilium_polylines = centerlines
        self._state.invalidate_label_cache(target)
        self._prune_relationships_to_current_labels()
        self._discard_undo_entry(entry.token, discard_delta=False)
        self.clear_brush_burst(target)
        layer.refresh()
        self.capture_brush_snapshot(target)
        self._refresh_linking()
        self._refresh_basal_body()
        self._on_annotation_mutated()
        self._set_status("brush edit undone")
        return True

    def can_undo_brush_edit(
        self,
        target: str,
        token: object | None = None,
    ) -> bool:
        entry = self._find_undo_entry(target, token)
        if entry is None:
            return False
        layer = self._get_target_layer(target)
        if layer is None or not same_layer(entry.layer, layer):
            return False
        return self.histories[target].depth() > 0

    # ------------------------------------------------------------------
    # Burst management
    # ------------------------------------------------------------------

    def clear_brush_burst(self, target: str) -> None:
        self._burst_snapshots[target] = None
        self._burst_layers[target] = None
        self._burst_link_session_tokens[target] = None
        self._burst_basal_session_tokens[target] = None
        self._burst_basal_before[target] = {}
        self._burst_recorded[target] = False
        self._burst_rows[target] = []
        self._burst_cols[target] = []
        self._burst_prior[target] = []

    def clear_all_brush_bursts(self) -> None:
        for target in tuple(self._burst_snapshots):
            self.clear_brush_burst(target)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def clear_snapshot(self, target: str) -> None:
        self._snapshots[target] = None
        self._snapshot_layers[target] = None

    def clear_all_histories(self) -> None:
        for history in self.histories.values():
            history.clear()
        self._undo_entries.clear()
        self._object_undo_snapshots.clear()
        self._replacement_extras.clear()
        self._replacements.clear()
        self._link_run_folds_into_replacement = False
        self._folded_link_run_listener = None
        self.clear_all_brush_bursts()

    def clear_history_for_layer(self, layer) -> None:
        for target in tuple(self.histories):
            self._remove_entries_for_layer(target, layer)
            if same_layer(self._snapshot_layers.get(target), layer):
                self.clear_snapshot(target)
            if same_layer(self._burst_layers.get(target), layer):
                self.clear_brush_burst(target)

    def _push_brush_delta(
        self,
        target: str,
        layer,
        delta: AnnotationEditDelta,
        history_id: str,
        *,
        object_snapshot: _ObjectStateSnapshot | None = None,
    ) -> bool:
        if not self.histories[target].push(delta):
            return False
        entry = self._append_undo_entry(target, layer)
        if object_snapshot is not None:
            self._object_undo_snapshots[entry.token] = object_snapshot
        self._record_workspace_edit(history_id, token=entry.token)
        return True

    def _append_undo_entry(self, target: str, layer) -> _BrushUndoEntry:
        entry = _BrushUndoEntry(
            token=self._next_undo_token,
            target=target,
            layer=layer,
        )
        self._next_undo_token += 1
        self._undo_entries.append(entry)
        self._prune_entries_to_history_depth(target)
        return entry

    def _resolve_undo_entry(
        self,
        target: str,
        token: object | None,
    ) -> _BrushUndoEntry | None:
        entries = [entry for entry in self._undo_entries if entry.target == target]
        if not entries:
            return None
        entry = entries[-1]
        if token is None:
            return entry
        if entry.token == token:
            return entry
        return None

    def _find_undo_entry(
        self,
        target: str,
        token: object | None,
    ) -> _BrushUndoEntry | None:
        entries = [entry for entry in self._undo_entries if entry.target == target]
        if token is None:
            return entries[-1] if entries else None
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        for entry in reversed(entries):
            if entry.token == expected:
                return entry
        return None

    def _discard_undo_entry(
        self,
        token: int,
        *,
        discard_delta: bool = True,
    ) -> None:
        entry = next(
            (candidate for candidate in self._undo_entries if candidate.token == token),
            None,
        )
        if entry is None:
            return
        if discard_delta:
            self.histories[entry.target].discard_last()
        self._object_undo_snapshots.pop(token, None)
        self._replacement_extras.pop(token, None)
        self._undo_entries = [
            candidate for candidate in self._undo_entries if candidate.token != token
        ]

    def _prune_entries_to_history_depth(self, target: str) -> None:
        depth = self.histories[target].depth()
        entries = [entry for entry in self._undo_entries if entry.target == target]
        excess = len(entries) - depth
        if excess <= 0:
            return
        discarded = {entry.token for entry in entries[:excess]}
        for token in discarded:
            self._object_undo_snapshots.pop(token, None)
        self._undo_entries = [entry for entry in self._undo_entries if entry.token not in discarded]

    def _remove_entries_for_layer(self, target: str, layer) -> None:
        target_entries = [entry for entry in self._undo_entries if entry.target == target]
        if not target_entries:
            return
        deltas = list(self.histories[target]._stack)
        if len(target_entries) != len(deltas):
            self.histories[target].clear()
            for entry in target_entries:
                self._object_undo_snapshots.pop(entry.token, None)
                self._replacement_extras.pop(entry.token, None)
            self._undo_entries = [entry for entry in self._undo_entries if entry.target != target]
            return
        kept_entries: list[_BrushUndoEntry] = []
        kept_deltas = []
        for entry, delta in zip(target_entries, deltas, strict=True):
            if same_layer(entry.layer, layer):
                continue
            kept_entries.append(entry)
            kept_deltas.append(delta)
        if len(kept_entries) == len(target_entries):
            return
        history = self.histories[target]
        history.clear()
        for delta in kept_deltas:
            history.push(delta)
        kept_tokens = {entry.token for entry in kept_entries}
        for entry in target_entries:
            if entry.token not in kept_tokens:
                self._object_undo_snapshots.pop(entry.token, None)
                self._replacement_extras.pop(entry.token, None)
        self._undo_entries = [
            entry
            for entry in self._undo_entries
            if entry.target != target or entry.token in kept_tokens
        ]

    def _restore_object_undo_snapshot(self, token: int) -> None:
        snapshot = self._object_undo_snapshots.pop(int(token), None)
        if snapshot is None:
            return
        object_masks, object_records = self._object_state_for_target(snapshot.target)
        object_masks.clear()
        object_masks.update(snapshot.masks)
        object_records.clear()
        object_records.update(snapshot.records)

    def _object_state_for_target(self, target: str) -> tuple[dict[int, object], dict[int, object]]:
        if target == "nucleus":
            return self._state.nucleus_object_masks, self._state.nucleus_objects
        return self._state.cilium_object_masks, self._state.cilium_objects

    def _record_workspace_edit(self, history_id: str, *, token: int) -> None:
        self._workspace_history.record(history_id, token=token)
        if self._on_workspace_edit_recorded is not None:
            self._on_workspace_edit_recorded()

    def _prune_relationships_to_current_labels(self) -> None:
        cilium_ids = self._current_cilium_label_ids()
        stale_parent_links: set[int] = {
            int(cilium_id)
            for cilium_id in self._state.link.links
            if not self._label_exists(int(cilium_id), cilium_ids)
        }
        stale_basal_body_ids = {
            int(cilium_id)
            for cilium_id in self._state.basal_body.annotations
            if not self._label_exists(int(cilium_id), cilium_ids)
        }
        self._state.relationships.notify_cilium_ids_disappeared(
            link_ids=stale_parent_links,
            basal_body_ids=stale_basal_body_ids,
        )

    def _current_cilium_label_ids(self) -> set[int] | None:
        # Object masks are the canonical instance store and the label raster is
        # a lossy lowest-id-wins projection of them, so a cilium hidden beneath
        # lower-id neighbours has no raster pixels while still existing. Reading
        # the raster alone here would treat it as deleted and prune the
        # annotator's parent link and basal-body record.
        return self._state.live_instance_ids("cilium")

    @staticmethod
    def _label_exists(label_id: int, label_ids: set[int] | None) -> bool:
        return label_ids is None or int(label_id) in label_ids
