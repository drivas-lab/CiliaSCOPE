"""Bind optional durable write ownership to one explicit operation.

Writers announce each file they are about to write through
:func:`register_file`. Outside a :func:`tracking` block nothing happens;
inside one the owner is told and may refuse by raising before anything is
written. Tree digests and inventories leave out a path the owner has
verified on its own (:func:`excluded`).
"""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_owner = ContextVar("durable_write_owner", default=None)


@contextmanager
def tracking(owner):
    """Make ``owner`` the durable-write owner for the block's duration, in this context."""
    token = _owner.set(owner)
    try:
        yield owner
    finally:
        _owner.reset(token)


def current_owner():
    """The owner of the innermost :func:`tracking` block, or ``None`` outside one."""
    return _owner.get()


def register_file(temporary: Path, destination: Path, *, source: Path | None = None,
                  data: bytes | None = None, replace: bool = False) -> None:
    """Tell the active owner, if any, that ``temporary`` is about to be written as ``destination``.

    ``source`` (the file the bytes come from), ``data`` (the bytes, when the
    writer holds them) and ``replace`` are passed to the owner unchanged.
    Whatever the owner raises propagates to the writer.
    """
    owner = current_owner()
    if owner is not None:
        owner.register_file(temporary, destination, source=source, data=data, replace=replace)


def register_directory(directory: Path, members: tuple[Path, ...]) -> None:
    """Pass ``directory`` and its ``members`` to the active owner, if any."""
    owner = current_owner()
    if owner is not None:
        owner.register_directory(directory, members)


def excluded(path: Path) -> bool:
    """Exclude only a path individually verified by the active owner."""
    owner = current_owner()
    return owner is not None and path.absolute() in owner.excluded
