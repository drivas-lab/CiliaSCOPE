"""Resolve working-copy edits, save requests and write results into the next state and
ordered commands.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from ciliascope.io.workspace.persistence_identity import (
    ActionToken,
    PersistenceActionKind,
    PersistenceKey,
    PersistenceState,
)


class ActionOutcome(StrEnum):
    """How a requested action ended: saved, failed, or replaced by a later request."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SUPERSEDED = "superseded"


@dataclass(frozen=True)
class StartWrite:
    """Command: write the working copy as it stands at ``key``."""

    key: PersistenceKey


@dataclass(frozen=True)
class ActionResolved:
    """Command: answer the action ``token`` with ``outcome``."""

    token: ActionToken
    outcome: ActionOutcome


PersistenceCommand = StartWrite | ActionResolved


@dataclass(frozen=True)
class _Waiter:
    key: PersistenceKey
    token: ActionToken


@dataclass(frozen=True)
class PersistenceMachine:
    """Immutable persistence state for one open source: ``source_epoch`` (incremented on
    discard, restore, or source change), ``persistence`` generations,
    ``next_action_sequence``, ``active_action``, and ``waiters``.
    """

    source_epoch: int
    persistence: PersistenceState
    next_action_sequence: int
    active_action: ActionToken | None
    waiters: tuple[_Waiter, ...]

    @classmethod
    def initial(cls, *, source_epoch: int = 0) -> PersistenceMachine:
        """A machine at ``source_epoch`` with nothing edited, written or requested."""
        return cls(
            source_epoch=source_epoch,
            persistence=PersistenceState(
                dirty_generation=0,
                durable_generation=0,
                inflight=None,
                pending_generation=None,
                failed_generation=None,
            ),
            next_action_sequence=1,
            active_action=None,
            waiters=(),
        )


@dataclass(frozen=True)
class PersistenceTransition:
    """The machine after one event, and the commands the caller carries out in order."""

    machine: PersistenceMachine
    commands: tuple[PersistenceCommand, ...] = ()


@dataclass(frozen=True)
class MarkDirty:
    """An edit was made: the dirty generation advances by one.

    While a write is under way the new generation becomes the pending one,
    written next when that write succeeds.
    """


@dataclass(frozen=True)
class RequestAction:
    """Request action ``kind``, superseding any active action. ``save``,
    ``navigate_save``, ``finalize``, and ``close`` wait for the current dirty
    generation to become durable (starting a write if idle). ``navigate_discard`` and
    ``restore`` reset generations, increment ``source_epoch``, and succeed
    immediately. Unsupported kinds raise ``ValueError``.
    """

    kind: PersistenceActionKind


@dataclass(frozen=True)
class RetryWrite:
    """Write the dirty generation again, when no write is under way and it is not saved."""


@dataclass(frozen=True)
class ChangeSource:
    """Another source was opened: a fresh machine at the next epoch; any unanswered action is superseded."""


@dataclass(frozen=True)
class WriteSucceeded:
    """Report that the write for ``key`` succeeded. Ignored unless ``key`` is the
    current epoch's inflight write. Resolves satisfied waiters and starts a follow-up
    write if newer dirty or pending edits exist.
    """

    key: PersistenceKey


@dataclass(frozen=True)
class WriteFailed:
    """Report that the write for ``key`` failed. Ignored unless ``key`` is the current
    epoch's inflight write. Treated as saved when a later durable write already
    covered ``key`` unless ``stands_after_a_later_save`` is true. Otherwise, fails
    waiters and records ``failed_generation``.
    """

    key: PersistenceKey
    stands_after_a_later_save: bool = False


@dataclass(frozen=True)
class RecordDurable:
    """Record an immediate out-of-band save of ``key`` when it matches the current epoch
    and ``dirty_generation`` and advances ``durable_generation``, clearing any
    failure.
    """

    key: PersistenceKey


PersistenceEvent = (
    MarkDirty
    | RequestAction
    | RetryWrite
    | ChangeSource
    | WriteSucceeded
    | WriteFailed
    | RecordDurable
)

_SAVE_LIKE_ACTIONS = frozenset(
    ("save", "navigate_save", "finalize", "close")
)
_INVALIDATING_ACTIONS = frozenset(("navigate_discard", "restore"))


def reduce_persistence(
    machine: PersistenceMachine,
    event: PersistenceEvent,
) -> PersistenceTransition:
    """Apply one :data:`PersistenceEvent` to ``machine`` and return the updated machine
    plus ordered :class:`StartWrite` and :class:`ActionResolved` commands.

    Raises ``TypeError`` for unsupported event types and ``ValueError`` for
    unsupported :class:`RequestAction` kinds.
    """

    if isinstance(event, MarkDirty):
        return _mark_dirty(machine)
    if isinstance(event, RequestAction):
        return _request_action(machine, event.kind)
    if isinstance(event, RetryWrite):
        return _retry_write(machine)
    if isinstance(event, ChangeSource):
        return _change_source(machine)
    if isinstance(event, WriteSucceeded):
        return _write_succeeded(machine, event.key)
    if isinstance(event, WriteFailed):
        return _write_failed(machine, event.key, event.stands_after_a_later_save)
    if isinstance(event, RecordDurable):
        return _record_durable(machine, event.key)
    raise TypeError(f"unsupported persistence event {type(event).__name__}")


def _mark_dirty(machine: PersistenceMachine) -> PersistenceTransition:
    state = machine.persistence
    dirty = state.dirty_generation + 1
    pending = dirty if state.inflight is not None else state.pending_generation
    return PersistenceTransition(
        replace(
            machine,
            persistence=replace(
                state,
                dirty_generation=dirty,
                pending_generation=pending,
            ),
        )
    )


def _record_durable(
    machine: PersistenceMachine,
    key: PersistenceKey,
) -> PersistenceTransition:
    state = machine.persistence
    if (
        key.source_epoch != machine.source_epoch
        or key.generation != state.dirty_generation
        or key.generation <= state.durable_generation
    ):
        return PersistenceTransition(machine)
    return PersistenceTransition(
        replace(
            machine,
            persistence=replace(
                state,
                durable_generation=key.generation,
                pending_generation=(
                    None
                    if (state.pending_generation or 0) <= key.generation
                    else state.pending_generation
                ),
                failed_generation=None,
            ),
        )
    )


def _new_action(
    machine: PersistenceMachine,
    kind: PersistenceActionKind,
) -> tuple[PersistenceMachine, ActionToken, tuple[PersistenceCommand, ...]]:
    commands: tuple[PersistenceCommand, ...] = ()
    if machine.active_action is not None:
        commands = (
            ActionResolved(machine.active_action, ActionOutcome.SUPERSEDED),
        )
    token = ActionToken(
        source_epoch=machine.source_epoch,
        sequence=machine.next_action_sequence,
        kind=kind,
    )
    return (
        replace(
            machine,
            next_action_sequence=machine.next_action_sequence + 1,
            active_action=token,
            waiters=(),
        ),
        token,
        commands,
    )


def _request_action(
    machine: PersistenceMachine,
    kind: PersistenceActionKind,
) -> PersistenceTransition:
    if kind not in _SAVE_LIKE_ACTIONS | _INVALIDATING_ACTIONS:
        raise ValueError(f"unsupported persistence action {kind!r}")
    machine, token, commands = _new_action(machine, kind)
    state = machine.persistence

    if kind in _INVALIDATING_ACTIONS:
        next_epoch = machine.source_epoch + 1
        state = PersistenceState(
            dirty_generation=0,
            durable_generation=0,
            inflight=None,
            pending_generation=None,
            failed_generation=None,
        )
        return PersistenceTransition(
            replace(
                machine,
                source_epoch=next_epoch,
                persistence=state,
                active_action=None,
            ),
            commands + (ActionResolved(token, ActionOutcome.SUCCEEDED),),
        )

    target = PersistenceKey(machine.source_epoch, state.dirty_generation)
    if state.durable_generation >= target.generation:
        return PersistenceTransition(
            replace(machine, active_action=None),
            commands + (ActionResolved(token, ActionOutcome.SUCCEEDED),),
        )

    waiter = _Waiter(target, token)
    if state.inflight is not None:
        pending = max(
            state.pending_generation or 0,
            target.generation,
        )
        return PersistenceTransition(
            replace(
                machine,
                persistence=replace(state, pending_generation=pending),
                waiters=(waiter,),
            ),
            commands,
        )

    return PersistenceTransition(
        replace(
            machine,
            persistence=replace(
                state,
                inflight=target,
                pending_generation=None,
                failed_generation=None,
            ),
            waiters=(waiter,),
        ),
        commands + (StartWrite(target),),
    )


def _write_succeeded(
    machine: PersistenceMachine,
    key: PersistenceKey,
) -> PersistenceTransition:
    state = machine.persistence
    if state.inflight != key or key.source_epoch != machine.source_epoch:
        return PersistenceTransition(machine)
    return _write_ended_with_its_edits_saved(machine, key)


def _write_ended_with_its_edits_saved(
    machine: PersistenceMachine,
    key: PersistenceKey,
) -> PersistenceTransition:
    """Complete the inflight write of ``key`` when its edits are durable (directly or
    via :class:`RecordDurable`), resolving satisfied waiters and scheduling a
    follow-up write only if newer edits remain.
    """

    state = machine.persistence
    durable = max(state.durable_generation, key.generation)
    resolved_commands: list[PersistenceCommand] = []
    remaining_waiters = []
    active_action = machine.active_action
    for waiter in machine.waiters:
        if waiter.key.source_epoch == key.source_epoch and (
            waiter.key.generation <= durable
        ):
            resolved_commands.append(
                ActionResolved(waiter.token, ActionOutcome.SUCCEEDED)
            )
            if active_action == waiter.token:
                active_action = None
        else:
            remaining_waiters.append(waiter)

    latest = max(state.pending_generation or 0, state.dirty_generation)
    next_key = (
        PersistenceKey(machine.source_epoch, latest)
        if latest > durable
        else None
    )
    next_state = replace(
        state,
        durable_generation=durable,
        inflight=next_key,
        pending_generation=None,
        failed_generation=None,
    )
    commands: tuple[PersistenceCommand, ...] = tuple(resolved_commands)
    if next_key is not None:
        commands = (StartWrite(next_key), *commands)
    return PersistenceTransition(
        replace(
            machine,
            persistence=next_state,
            active_action=active_action,
            waiters=tuple(remaining_waiters),
        ),
        commands,
    )


def _write_failed(
    machine: PersistenceMachine,
    key: PersistenceKey,
    stands_after_a_later_save: bool = False,
) -> PersistenceTransition:
    state = machine.persistence
    if state.inflight != key or key.source_epoch != machine.source_epoch:
        return PersistenceTransition(machine)
    if write_is_covered_by_a_later_save(machine, key) and not stands_after_a_later_save:
        # A write made at once while this one was under way saved a later
        # generation of the same source, so every edit this write held is
        # saved: its failure loses nothing and is not one.
        return _write_ended_with_its_edits_saved(machine, key)
    commands = tuple(
        ActionResolved(waiter.token, ActionOutcome.FAILED)
        for waiter in machine.waiters
    )
    return PersistenceTransition(
        replace(
            machine,
            persistence=replace(
                state,
                inflight=None,
                failed_generation=key.generation,
            ),
            active_action=None,
            waiters=(),
        ),
        commands,
    )


def write_is_covered_by_a_later_save(
    machine: PersistenceMachine,
    key: PersistenceKey,
) -> bool:
    """Return whether ``key`` is the current epoch's inflight write and
    ``durable_generation >= key.generation`` (already covered by a concurrent
    :class:`RecordDurable`).
    """

    state = machine.persistence
    return bool(
        key.source_epoch == machine.source_epoch
        and state.inflight == key
        and state.durable_generation >= key.generation
    )


def _retry_write(machine: PersistenceMachine) -> PersistenceTransition:
    state = machine.persistence
    if state.inflight is not None or (
        state.dirty_generation <= state.durable_generation
    ):
        return PersistenceTransition(machine)
    key = PersistenceKey(machine.source_epoch, state.dirty_generation)
    return PersistenceTransition(
        replace(
            machine,
            persistence=replace(
                state,
                inflight=key,
                pending_generation=None,
                failed_generation=None,
            ),
        ),
        (StartWrite(key),),
    )


def _change_source(machine: PersistenceMachine) -> PersistenceTransition:
    commands: tuple[PersistenceCommand, ...] = ()
    if machine.active_action is not None:
        commands = (
            ActionResolved(machine.active_action, ActionOutcome.SUPERSEDED),
        )
    return PersistenceTransition(
        PersistenceMachine.initial(source_epoch=machine.source_epoch + 1),
        commands,
    )


__all__ = [
    "ActionOutcome",
    "ActionResolved",
    "ChangeSource",
    "MarkDirty",
    "PersistenceMachine",
    "PersistenceTransition",
    "RequestAction",
    "RetryWrite",
    "StartWrite",
    "WriteFailed",
    "WriteSucceeded",
    "write_is_covered_by_a_later_save",
    "reduce_persistence",
]
