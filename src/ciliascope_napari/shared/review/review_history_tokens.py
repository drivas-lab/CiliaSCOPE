"""Shared token/snapshot helpers for review edit-history stacks."""

from __future__ import annotations

from collections.abc import Sequence


def changed_keys(
    before: dict[int, object],
    after: dict[int, object],
) -> tuple[int, ...]:
    """Return sorted ids whose mapping value changed across snapshots."""
    return tuple(
        int(key)
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    )


def resolve_latest_snapshot[SnapshotT](
    snapshots: Sequence[SnapshotT],
    token: object | None,
) -> SnapshotT | None:
    """Resolve an undo target from the latest snapshot/token pair."""
    if not snapshots:
        return None
    snapshot = snapshots[-1]
    if token is None:
        return snapshot
    return snapshot if getattr(snapshot, "token", None) == token else None


def find_snapshot_by_token[SnapshotT](
    snapshots: Sequence[SnapshotT],
    token: object | None,
) -> SnapshotT | None:
    """Find any snapshot by token, searching newest-first."""
    if token is None:
        return resolve_latest_snapshot(snapshots, None)
    try:
        expected = int(token)
    except (TypeError, ValueError):
        return None
    for snapshot in reversed(snapshots):
        if getattr(snapshot, "token", None) == expected:
            return snapshot
    return None


def latest_token[SnapshotT](snapshots: Sequence[SnapshotT]) -> int | None:
    """Return token for the latest snapshot, if present."""
    if not snapshots:
        return None
    token = getattr(snapshots[-1], "token", None)
    return None if token is None else int(token)
