"""Single-flight background writer for detached working snapshots."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import numpy as np
from qtpy.QtCore import QObject, QThread, Signal

from ciliascope.io.workspace.durable_fs import (
    DurabilityCapabilityError,
    rename_refused_sentence,
)
from ciliascope.io.workspace.persistence_identity import PersistenceKey
from ciliascope.io.workspace.recovery_store import (
    AUTOSAVE_SUPERSEDED_REASON,
    AutosaveSuperseded,
    RecoveryStore,
)
from ciliascope.io.workspace.working_annotations import WorkingAnnotationSnapshot
from ciliascope_napari.shared.workers import run_in_background


@dataclass(frozen=True)
class DetachedSnapshotWrite:
    key: PersistenceKey
    workspace_root: Path
    snapshot: WorkingAnnotationSnapshot
    slot: str = "current"


@dataclass(frozen=True)
class PersistenceWriteResult:
    key: PersistenceKey
    path: Path
    sample_id: str
    source_fingerprint: str
    summary: str
    generation_id: str


@dataclass(frozen=True)
class PersistenceWriteFailure:
    """A write that did not land.

    ``refused`` is the error of a rename Windows kept refusing because
    another program had the workspace folder open, and ``None`` for any
    other failure. The coordinator words such a failure for the person and
    repeats the save; ``message`` is then the plain sentence.
    """

    key: PersistenceKey
    message: str
    refused: DurabilityCapabilityError | None = None


@dataclass(frozen=True)
class _RefusedWrite:
    """What the worker returns in place of a result when the rename was refused."""

    key: PersistenceKey
    error: DurabilityCapabilityError


@dataclass(frozen=True)
class _SupersededWrite:
    """What the worker returns when the store kept a later state instead of this one."""

    key: PersistenceKey


@dataclass(frozen=True)
class DurableWorkingCheckpoint:
    key: PersistenceKey
    path: Path
    source_fingerprint: str
    generation_id: str | None = None


class PersistenceWorker(QObject):
    """Own at most one non-cancellable snapshot write at a time."""

    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(
        self,
        *,
        write_snapshot: Callable[..., Path] | None = None,
        store: RecoveryStore | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._write_snapshot = write_snapshot
        self._store = store
        self._thread: QThread | None = None
        self._active: DetachedSnapshotWrite | None = None

    def enqueue(self, request: DetachedSnapshotWrite) -> None:
        if self._active is not None:
            raise RuntimeError("a persistence write is already running")
        _assert_worker_owned(request.snapshot)
        store = self._store
        if store is None:
            raise RuntimeError("persistence worker has no source recovery store")
        self._active = request

        def write() -> PersistenceWriteResult | _RefusedWrite | _SupersededWrite:
            if self._write_snapshot is not None:
                self._write_snapshot(
                    request.workspace_root,
                    request.snapshot,
                    slot=request.slot,
                )
            try:
                heads = store.write_autosave(
                    request.snapshot,
                    key=request.key,
                )
            except DurabilityCapabilityError as error:
                if not error.refused_while_in_use:
                    raise
                # Returned, not raised: the failure callback of a background
                # worker carries text only, and the coordinator needs the
                # error to tell this refusal from any other failure.
                return _RefusedWrite(request.key, error)
            except AutosaveSuperseded:
                # A later state of the image was written while this one
                # waited, so this one was not. Reported as a write that did
                # not land, which the coordinator does not count as a failure
                # when it saved that later state itself; returned, not
                # raised, so it is not logged as an error.
                return _SupersededWrite(request.key)
            if heads.autosave is None:
                raise RuntimeError("autosave did not establish a verified generation")
            descriptor = heads.autosave
            path = store.generations_root / descriptor.generation_id
            return PersistenceWriteResult(
                key=request.key,
                path=Path(path),
                sample_id=request.snapshot.sample_id,
                source_fingerprint=request.snapshot.source_fingerprint,
                summary=request.snapshot.instance_inventory().describe(),
                generation_id=descriptor.generation_id,
            )

        self._thread = run_in_background(
            write,
            self._on_succeeded,
            lambda message: self._on_failed(request.key, message),
        )

    def is_running(self) -> bool:
        return self._active is not None

    def bind_store(self, store: RecoveryStore | None) -> None:
        """Bind one source-epoch store only while no write is active."""

        if self.is_running():
            raise RuntimeError("cannot change recovery store while a write is active")
        self._store = store

    def shutdown(self) -> bool:
        """Return whether no write remains; never abandon a live writer."""

        return not self.is_running()

    def _on_succeeded(self, result: object) -> None:
        if isinstance(result, _RefusedWrite):
            self._active = None
            self._thread = None
            self.failed.emit(
                PersistenceWriteFailure(
                    result.key,
                    rename_refused_sentence(in_use_known=result.error.in_use_known),
                    refused=result.error,
                )
            )
            return
        if isinstance(result, _SupersededWrite):
            self._active = None
            self._thread = None
            self.failed.emit(
                PersistenceWriteFailure(result.key, f"{AUTOSAVE_SUPERSEDED_REASON}.")
            )
            return
        if not isinstance(result, PersistenceWriteResult):
            if self._active is not None:
                self._on_failed(
                    self._active.key,
                    "the draft writer returned no result; details are in the session log.",
                )
            return
        self._active = None
        self._thread = None
        self.succeeded.emit(result)

    def _on_failed(self, key: PersistenceKey, message: str) -> None:
        self._active = None
        self._thread = None
        self.failed.emit(PersistenceWriteFailure(key, message))


def _assert_worker_owned(snapshot: WorkingAnnotationSnapshot) -> None:
    """Reject live Qt objects and writable arrays before crossing threads."""

    seen: set[int] = set()

    def visit(value: object, path: str) -> None:
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, QObject):
            raise TypeError(f"worker request contains QObject at {path}")
        if isinstance(value, np.ndarray):
            if value.flags.writeable:
                raise ValueError(f"worker request contains writable array at {path}")
            return
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(key, f"{path}.key")
                visit(item, f"{path}[{key!r}]")
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        if is_dataclass(value):
            for descriptor in fields(value):
                visit(getattr(value, descriptor.name), f"{path}.{descriptor.name}")

    visit(snapshot, "snapshot")


__all__ = [
    "DetachedSnapshotWrite",
    "DurableWorkingCheckpoint",
    "PersistenceWorker",
    "PersistenceWriteFailure",
    "PersistenceWriteResult",
]
