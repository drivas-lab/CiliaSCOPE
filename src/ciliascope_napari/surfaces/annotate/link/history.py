"""Undo-history state for parent-nucleus links."""

from __future__ import annotations

from dataclasses import dataclass, field

from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    ParentLink,
)
from ciliascope_napari.shared.review import review_history_tokens as review_history
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.registries.link_registry import LinkSessionSnapshotToken


def nucleus_ids_for_state(state: AnnotationState) -> set[int]:
    if state.nucleus_objects:
        return {
            int(nucleus_id)
            for nucleus_id, nucleus_object in state.nucleus_objects.items()
            if nucleus_object.review_status == ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
        }
    return set(state.nucleus_label_ids())


@dataclass
class _LinkSnapshot:
    link_session_token: LinkSessionSnapshotToken | None
    cilium_layer: object | None
    nucleus_layer: object | None
    drifted_reviewed_ids: set[int] | None = None
    action_keys: tuple[int, ...] | None = None
    nucleus_bound: bool = True
    token: int | None = None
    layer_bound: bool = True

    def matches_layers(self, state: AnnotationState) -> bool:
        if self.layer_bound:
            if not same_layer(state.layers.mask_layer, self.cilium_layer):
                return False
            if self.nucleus_bound and not same_layer(
                state.layers.nucleus_mask_layer,
                self.nucleus_layer,
            ):
                return False
        return True

    def references_layer(self, layer: object) -> bool:
        if not self.layer_bound:
            return False
        return same_layer(layer, self.cilium_layer) or (
            self.nucleus_bound and same_layer(layer, self.nucleus_layer)
        )

    def restore(self, state: AnnotationState) -> bool:
        if self.link_session_token is None:
            return False
        cilium_ids = set(cilium_ids_for_state(state))
        nucleus_ids = set(nucleus_ids_for_state(state))
        snapshot_links = self.link_session_token.parent_links
        keys = (
            self.action_keys
            if self.action_keys is not None
            else tuple(int(key) for key in snapshot_links)
        )
        before = dict(state.link.links)
        for cilium_id in keys:
            saved_link = snapshot_links.get(int(cilium_id))
            saved_cilium_id = int(getattr(saved_link, "cilium_id", cilium_id))
            parent_nucleus_id = getattr(saved_link, "parent_nucleus_id", None)
            stale_parent = (
                parent_nucleus_id is not None and int(parent_nucleus_id) not in nucleus_ids
            )
            if (
                int(cilium_id) not in cilium_ids
                or saved_cilium_id not in cilium_ids
                or stale_parent
            ):
                state.link.remove_link(int(cilium_id))
                continue
            if saved_link is None:
                state.link.remove_link(int(cilium_id))
            elif state.link.links.get(int(cilium_id)) != saved_link:
                state.link.set_link(int(cilium_id), saved_link)
        return before != dict(state.link.links)


@dataclass
class LinkHistory:
    """Snapshot stack for parent-link edits."""

    max_ops: int = 32
    drifted_reviewed_ids: set[int] | None = None
    _snapshots: list[_LinkSnapshot] = field(default_factory=list)
    _next_token: int = 0
    _latest_token: int | None = None

    def capture(
        self,
        state: AnnotationState,
        *,
        nucleus_bound: bool = True,
    ) -> _LinkSnapshot:
        return _LinkSnapshot(
            link_session_token=state.link.record_session_snapshot(),
            cilium_layer=state.layers.mask_layer,
            nucleus_layer=state.layers.nucleus_mask_layer,
            drifted_reviewed_ids=(
                None if self.drifted_reviewed_ids is None else set(self.drifted_reviewed_ids)
            ),
            nucleus_bound=nucleus_bound,
        )

    def record_snapshot(
        self,
        snapshot: _LinkSnapshot | dict[int, ParentLink],
        state: AnnotationState | None = None,
    ) -> None:
        if isinstance(snapshot, dict):
            snapshot = _LinkSnapshot(
                link_session_token=LinkSessionSnapshotToken(parent_links=dict(snapshot)),
                cilium_layer=None,
                nucleus_layer=None,
                action_keys=tuple(int(key) for key in snapshot),
                nucleus_bound=False,
                layer_bound=False,
            )
        elif state is not None:
            if snapshot.action_keys is None and snapshot.link_session_token is not None:
                snapshot.action_keys = review_history.changed_keys(
                    snapshot.link_session_token.parent_links,
                    state.link.links,
                )
            link_changed = snapshot.action_keys is not None and bool(snapshot.action_keys)
            drift_changed = (
                self.drifted_reviewed_ids is not None
                and snapshot.drifted_reviewed_ids is not None
                and snapshot.drifted_reviewed_ids != self.drifted_reviewed_ids
            )
            if not link_changed and not drift_changed:
                return
        if snapshot.token is None:
            snapshot.token = self._next_token
            self._next_token += 1
        self._latest_token = snapshot.token
        self._snapshots.append(snapshot)
        while len(self._snapshots) > self.max_ops:
            self._snapshots.pop(0)

    def record(self, state: AnnotationState) -> None:
        self.record_snapshot(self.capture(state), state)

    def undo(
        self,
        state: AnnotationState,
        token: object | None = None,
    ) -> bool:
        if not self._snapshots:
            return False
        snapshot = self._resolve_snapshot(token)
        if snapshot is None:
            return False
        self._snapshots.pop()
        self._latest_token = review_history.latest_token(self._snapshots)
        if not snapshot.matches_layers(state):
            return False
        changed = snapshot.restore(state)
        if (
            self.drifted_reviewed_ids is not None
            and snapshot.drifted_reviewed_ids is not None
            and self.drifted_reviewed_ids != snapshot.drifted_reviewed_ids
        ):
            self.drifted_reviewed_ids.clear()
            self.drifted_reviewed_ids.update(snapshot.drifted_reviewed_ids)
            changed = True
        return changed

    def can_undo(self, state: AnnotationState, token: object | None = None) -> bool:
        if not self._snapshots:
            return False
        snapshot = self._find_snapshot(token)
        return snapshot is not None and snapshot.matches_layers(state)

    def depth(self) -> int:
        return len(self._snapshots)

    def clear(self) -> None:
        self._snapshots.clear()
        self._latest_token = None

    def clear_for_layer(self, layer: object) -> None:
        self._snapshots = [
            snapshot for snapshot in self._snapshots if not snapshot.references_layer(layer)
        ]
        self._latest_token = review_history.latest_token(self._snapshots)

    def latest_token(self) -> int | None:
        return self._latest_token

    def _resolve_snapshot(self, token: object | None) -> _LinkSnapshot | None:
        return review_history.resolve_latest_snapshot(self._snapshots, token)

    def _find_snapshot(self, token: object | None) -> _LinkSnapshot | None:
        return review_history.find_snapshot_by_token(self._snapshots, token)
