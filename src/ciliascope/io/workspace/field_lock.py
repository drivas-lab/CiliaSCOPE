"""Process-local re-entrant locking per resolved cohort field directory.

Serializes fast directory swaps and ``field_run.yaml`` writes between live editing
and background folder runs without being held across inference or numerical work.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path

_registry_guard = threading.Lock()
_locks: dict[str, threading.RLock] = {}


def _lock_for(field_dir: str | Path) -> threading.RLock:
    key = str(Path(field_dir).resolve())
    with _registry_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _locks[key] = lock
        return lock


@contextmanager
def field_dir_lock(field_dir: str | Path):
    """Acquire the process-local re-entrant write lock for resolved ``field_dir`` for
    the duration of the ``with`` block.
    """

    lock = _lock_for(field_dir)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


__all__ = ["field_dir_lock"]
