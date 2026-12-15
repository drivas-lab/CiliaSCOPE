"""Undo-history state for basal-body review edits."""

from __future__ import annotations

from dataclasses import dataclass, field

from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope_napari.shared.review import review_history_tokens as review_history
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.registries.basal_body_registry import (
    BasalBodyFullSnapshotToken,
)
from ciliascope.state.registries.link_registry import LinkFullSnapshotToken


@dataclass
class _BasalBodySnapshot:
    basal_full_snapshot_token: BasalBodyFullSnapshotToken
    link_full_snapshot_token: LinkFullSnapshotToken
    cilium_layer: object | None
    annotation_keys: tuple[int, ...] | None = None
    parent_link_keys: tuple[int, ...] | None = None
    token: int | None = None
    layer_bound: bool = True
    # For a run's step that also stands for the parent links proposed right
    # after it: the cilia whose link record that proposal changed, filled in
    # when the proposal has run. Undoing the step gives those records back as
    # they were before the run; a link written later by anything else keeps
    # its own undo step and is left alone.
    links_proposed_after: set[int] = field(default_factory=set)

    def matches_layer(self, state: AnnotationState) -> bool:
        return not self.layer_bound or same_layer(
            state.layers.mask_layer, self.cilium_layer
        )

    def references_layer(self, layer: object) -> bool:
        return self.layer_bound and same_layer(layer, self.cilium_layer)

    def restore(self, state: AnnotationState) -> bool:
        cilium_ids = set(cilium_ids_for_state(state))
        annotations = self.basal_full_snapshot_token.annotations
        parent_links = self.link_full_snapshot_token.parent_links
        link_keys = tuple(
            sorted(set(self._parent_link_restore_keys()) | self.links_proposed_after)
        )
        changed = False
        for cilium_id in self._annotation_restore_keys():
            saved = annotations.get(cilium_id)
            if cilium_id not in cilium_ids:
                if cilium_id in state.basal_body.annotations:
                    state.basal_body.remove_annotation(cilium_id)
                    changed = True
                continue
            if saved is None:
                if cilium_id in state.basal_body.annotations:
                    state.basal_body.remove_annotation(cilium_id)
                    changed = True
                continue
            if state.basal_body.annotation_for(cilium_id) != saved:
                state.basal_body.set_annotation(cilium_id, saved)
                changed = True
        for cilium_id in link_keys:
            saved = parent_links.get(cilium_id)
            saved_cilium_id = int(getattr(saved, "cilium_id", cilium_id))
            if cilium_id not in cilium_ids or saved_cilium_id not in cilium_ids:
                if cilium_id in state.link.links:
                    state.link.remove_link(cilium_id)
                    changed = True
                continue
            if saved is None:
                if cilium_id in state.link.links:
                    state.link.remove_link(cilium_id)
                    changed = True
                continue
            if state.link.links.get(cilium_id) != saved:
                state.link.set_link(cilium_id, saved)
                changed = True
        return changed

    def _annotation_restore_keys(self) -> tuple[int, ...]:
        if self.annotation_keys is not None:
            return self.annotation_keys
        return tuple(self.basal_full_snapshot_token.annotations)

    def _parent_link_restore_keys(self) -> tuple[int, ...]:
        if self.parent_link_keys is not None:
            return self.parent_link_keys
        return tuple(self.link_full_snapshot_token.parent_links)


@dataclass
class BasalBodyHistory:
    """Snapshot stack for basal-body review edits."""

    max_ops: int = 32
    _snapshots: list[_BasalBodySnapshot] = field(default_factory=list)
    _next_token: int = 0
    _latest_token: int | None = None
    _run_snapshot: _BasalBodySnapshot | None = None
    _run_recorded: bool = False

    def capture(self, state: AnnotationState) -> _BasalBodySnapshot:
        return _BasalBodySnapshot(
            basal_full_snapshot_token=state.basal_body.record_full_snapshot(),
            link_full_snapshot_token=state.link.record_full_snapshot(),
            cilium_layer=state.layers.mask_layer,
        )

    def record_snapshot(
        self,
        snapshot: _BasalBodySnapshot,
        state: AnnotationState,
    ) -> bool:
        if snapshot.annotation_keys is None:
            snapshot.annotation_keys = review_history.changed_keys(
                snapshot.basal_full_snapshot_token.annotations,
                state.basal_body.annotations,
            )
        if snapshot.parent_link_keys is None:
            snapshot.parent_link_keys = review_history.changed_keys(
                snapshot.link_full_snapshot_token.parent_links,
                state.link.links,
            )
        if not snapshot.annotation_keys and not snapshot.parent_link_keys:
            return False
        if snapshot.token is None:
            snapshot.token = self._next_token
            self._next_token += 1
        before_token = self._latest_token
        self._latest_token = snapshot.token
        self._snapshots.append(snapshot)
        while len(self._snapshots) > self.max_ops:
            self._snapshots.pop(0)
        return self._latest_token != before_token

    def record_run_annotation_change(
        self,
        state: AnnotationState,
        *,
        cilium_id: int,
        before: BasalBodyAnnotation | None,
    ) -> bool:
        after = state.basal_body.annotation_for(cilium_id)
        if after == before:
            return False
        snapshot = self._run_snapshot
        if snapshot is None:
            snapshot = _BasalBodySnapshot(
                basal_full_snapshot_token=BasalBodyFullSnapshotToken(annotations={}),
                link_full_snapshot_token=state.link.record_full_snapshot(),
                cilium_layer=state.layers.mask_layer,
                annotation_keys=(),
                parent_link_keys=(),
            )
            self._run_snapshot = snapshot
        keys = set(snapshot.annotation_keys or ())
        if cilium_id not in keys:
            if before is not None:
                snapshot.basal_full_snapshot_token.annotations[cilium_id] = before
            keys.add(cilium_id)
            snapshot.annotation_keys = tuple(sorted(keys))
        if self._run_recorded:
            return False
        recorded = self.record_snapshot(snapshot, state)
        self._run_recorded = snapshot.token is not None
        return recorded

    def undo(self, state: AnnotationState, token: object | None = None) -> bool:
        if not self._snapshots:
            return False
        run_snapshot = self._run_snapshot
        run_token = run_snapshot.token if run_snapshot is not None else None
        top_token = self._latest_token
        snapshot = self._resolve_snapshot(token)
        if snapshot is None:
            return False
        self._snapshots.pop()
        self._latest_token = review_history.latest_token(self._snapshots)
        if not snapshot.matches_layer(state):
            return False
        changed = snapshot.restore(state)
        if changed and run_snapshot is not None and (
            token == run_token or (token is None and top_token == run_token)
        ):
            self._run_snapshot = None
            self._run_recorded = False
        return changed

    def can_undo(self, state: AnnotationState, token: object | None = None) -> bool:
        if not self._snapshots:
            return False
        snapshot = self._find_snapshot(token)
        return snapshot is not None and snapshot.matches_layer(state)

    def depth(self) -> int:
        return len(self._snapshots)

    def clear(self) -> None:
        self._snapshots.clear()
        self._latest_token = None
        self._run_snapshot = None
        self._run_recorded = False

    def clear_for_layer(self, layer: object) -> None:
        self._snapshots = [
            snapshot for snapshot in self._snapshots if not snapshot.references_layer(layer)
        ]
        self._latest_token = review_history.latest_token(self._snapshots)
        if self._run_snapshot is not None and self._run_snapshot.references_layer(layer):
            self._run_snapshot = None
            self._run_recorded = False

    def clear_run_snapshot(self) -> None:
        self._run_snapshot = None
        self._run_recorded = False

    def latest_token(self) -> int | None:
        return self._latest_token

    def _resolve_snapshot(
        self,
        token: object | None,
    ) -> _BasalBodySnapshot | None:
        return review_history.resolve_latest_snapshot(self._snapshots, token)

    def _find_snapshot(
        self,
        token: object | None,
    ) -> _BasalBodySnapshot | None:
        return review_history.find_snapshot_by_token(self._snapshots, token)
