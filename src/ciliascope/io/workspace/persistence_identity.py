"""Immutable epoch and generation identifiers for ordering working-copy writes and
discarding stale write reports in
:func:`ciliascope.io.workspace.persistence_state.reduce_persistence`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type PersistenceActionKind = Literal[
    "save",
    "navigate_save",
    "navigate_discard",
    "restore",
    "finalize",
    "close",
]


@dataclass(frozen=True)
class PersistenceKey:
    """One generation of one source epoch: what a single write saves."""

    source_epoch: int
    generation: int


@dataclass(frozen=True)
class ActionToken:
    """One requested action of ``kind``, numbered in request order and tagged with its source epoch."""

    source_epoch: int
    sequence: int
    kind: PersistenceActionKind


@dataclass(frozen=True)
class PersistenceState:
    """Per-source persistence counters: ``dirty_generation`` (0 before edits),
    ``durable_generation``, active ``inflight`` key, ``pending_generation`` edited
    while a write runs, and ``failed_generation`` (cleared on new write or save).
    """

    dirty_generation: int
    durable_generation: int
    inflight: PersistenceKey | None
    pending_generation: int | None
    failed_generation: int | None


__all__ = [
    "ActionToken",
    "PersistenceActionKind",
    "PersistenceKey",
    "PersistenceState",
]
