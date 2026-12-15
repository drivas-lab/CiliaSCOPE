"""Atomic file replacement.

A file written here is never seen half-written. The new bytes go to a
temporary sibling in the destination's directory (the same filesystem, so the
rename cannot turn into a copy), the temporary's data is flushed to disk, and
one :func:`os.replace` puts it in place. A reader sees the complete old file
or the complete new one. If the write fails, the temporary is removed and the
destination is untouched.

Durability here is best effort: a filesystem that refuses an fsync does not
turn a finished write into an error. Crash-recovery state whose durability
must be proven, not hoped for, is written through
:mod:`ciliascope.io.workspace.durable_fs`, which fails closed instead.

The temporary is named ``.<name>.tmp-<pid>-<random>``. The leading dot hides
it from package walkers, and the process id and random part keep two writers
of the same destination from sharing one temporary.
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO, Any


def temporary_sibling(path: Path, *, kind: str = "tmp") -> Path:
    """A fresh hidden name beside ``path`` to write its replacement under.

    Parameters
    ----------
    path : Path
        The destination the temporary will later replace.
    kind : str
        Word naming the temporary's purpose (``tmp``, ``backup``); it becomes
        part of the name.

    Returns
    -------
    Path
        ``.<name>.<kind>-<pid>-<random hex>`` in ``path``'s directory. Nothing
        is created on disk.
    """

    return path.parent / f".{path.name}.{kind}-{os.getpid()}-{uuid.uuid4().hex}"


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a temporary path; on success it replaces ``path`` in one rename.

    For writers that insist on a file name rather than a handle (an OME-TIFF
    or ZIP writer). The body must write the whole file at the yielded path.

    Parameters
    ----------
    path : str | Path
        The file to replace.

    Yields
    ------
    Path
        A hidden temporary sibling of ``path``. When the block completes it is
        fsynced (best effort) and renamed onto ``path``, then the directory is
        fsynced (best effort). If the block raises, the temporary is removed,
        ``path`` is untouched and the exception propagates.
    """

    destination = Path(path)
    temporary = temporary_sibling(destination)
    try:
        yield temporary
        fsync_file_best_effort(temporary)
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    fsync_parent_best_effort(destination.parent)


@contextmanager
def atomic_open(
    path: str | Path,
    mode: str = "wb",
    *,
    encoding: str | None = None,
    newline: str | None = None,
) -> Iterator[IO[Any]]:
    """Open a handle whose contents replace ``path`` when the block completes.

    Parameters
    ----------
    path : str | Path
        The file to replace.
    mode : str
        ``"w"`` for text or ``"wb"`` for bytes.
    encoding : str | None
        Text encoding, passed to :meth:`pathlib.Path.open`.
    newline : str | None
        Newline translation, passed to :meth:`pathlib.Path.open`.

    Yields
    ------
    IO[Any]
        A handle on a temporary sibling; see :func:`atomic_path`.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"w"`` or ``"wb"``: an append or read mode cannot
        mean replacing the whole file.
    """

    if mode not in {"w", "wb"}:
        raise ValueError(f"atomic_open writes a whole file; mode must be 'w' or 'wb', got {mode!r}")
    with atomic_path(path) as temporary:
        with temporary.open(mode, encoding=encoding, newline=newline) as handle:
            yield handle
            handle.flush()


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Replace the file at ``path`` with ``data``."""

    with atomic_open(path, "wb") as handle:
        handle.write(data)


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Replace the file at ``path`` with ``text``, line endings written as given."""

    atomic_write_bytes(path, text.encode(encoding))


def promote_files_atomically(
    promotions: Sequence[tuple[Path, Path]],
    *,
    remove_paths: Sequence[Path] = (),
) -> None:
    """Move a set of written files onto their destinations, all or none.

    Parameters
    ----------
    promotions : Sequence[tuple[Path, Path]]
        ``(source, destination)`` pairs. Each ``source`` must already hold the
        fully written bytes and live on the same filesystem as its
        ``destination``.
    remove_paths : Sequence[Path]
        Destinations to delete, such as a stale table whose measurement
        category does not apply to this run. Removals are applied before
        promotions.

    Raises
    ------
    ValueError
        If a path is both a promotion destination and in ``remove_paths``;
        those intents contradict.
    Exception
        Whatever a link, unlink or rename raises, re-raised after the changes
        already applied are rolled back.

    Notes
    -----
    Each pair is moved with a single :func:`os.replace`, the only operation
    that touches the destination, so the destination always holds either its
    complete prior contents or the complete new contents.

    If any promotion or removal raises, the changes already applied are
    rolled back, the restored directories are fsynced, and no temporary or
    backup file is left behind. Prior contents are kept by hard-linking the
    existing file to a hidden backup name, which leaves the destination in
    place; a filesystem without hard links gets a byte copy instead. Each
    destination's directory is fsynced (best effort) right after its rename
    or removal lands.

    Across several files, a power loss mid-bundle can still leave a mix of
    complete-old and complete-new destinations, never a lost or truncated
    one: a POSIX filesystem offers no multi-file atomicity without a
    write-ahead log.
    """

    promotions = tuple((Path(src), Path(dst)) for src, dst in promotions)
    remove = tuple(Path(p) for p in remove_paths)

    overlap = {dst for _src, dst in promotions} & set(remove)
    if overlap:
        raise ValueError(
            "path is both a promotion destination and a removal target: "
            f"{sorted(str(p) for p in overlap)[0]}"
        )

    rollback: list[Callable[[], None]] = []
    backups: list[Path] = []
    try:
        for dst in remove:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                # The backup and its restore action are registered before the
                # file is linked aside, so a failure during the link or unlink
                # still leaves the backup tracked and the destination
                # restorable.
                backup = temporary_sibling(dst, kind="backup")
                backups.append(backup)
                rollback.append(lambda d=dst, b=backup: _restore_from_backup(b, d))
                _preserve_file(dst, backup)
                os.unlink(dst)
                fsync_parent_best_effort(dst.parent)
        for src, dst in promotions:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fsync_file_best_effort(src)
            if dst.exists():
                backup = temporary_sibling(dst, kind="backup")
                backups.append(backup)
                rollback.append(lambda d=dst, b=backup: _restore_from_backup(b, d))
                _preserve_file(dst, backup)
            else:
                rollback.append(lambda d=dst: d.unlink(missing_ok=True))
            os.replace(src, dst)
            fsync_parent_best_effort(dst.parent)
    except Exception:
        for undo in reversed(rollback):
            with suppress(Exception):
                undo()
        for backup in backups:
            with suppress(Exception):
                backup.unlink(missing_ok=True)
        # The restored state is made durable too, so a crash during recovery
        # cannot leave a half-rolled-back bundle on disk.
        restored_parents = {dst.parent for _src, dst in promotions} | {
            dst.parent for dst in remove
        }
        for parent in restored_parents:
            fsync_parent_best_effort(parent)
        raise
    else:
        for backup in backups:
            with suppress(Exception):
                backup.unlink(missing_ok=True)


def _preserve_file(path: Path, backup: Path) -> None:
    """Keep ``path``'s current bytes at ``backup`` without removing ``path``."""

    try:
        os.link(path, backup)
    except OSError:
        shutil.copy2(path, backup)


def _restore_from_backup(backup: Path, destination: Path) -> None:
    if backup.exists():
        os.replace(backup, destination)


def _fsync_best_effort(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError:
        pass


def _fsync_fd_for_path(path: str, flags: int) -> None:
    """Open one path with ``flags`` and best-effort fsync its descriptor."""

    fd: int | None = None
    try:
        fd = os.open(path, flags)
        _fsync_best_effort(fd)
    except OSError:
        return
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)


def _file_fsync_flags() -> int:
    # ``os.fsync`` is ``FlushFileBuffers`` on Windows, which needs a handle
    # with write access; on POSIX a read-only descriptor fsyncs and needs no
    # write permission. ``O_BINARY`` keeps Windows from opening in text mode.
    if os.name == "posix":
        return os.O_RDONLY
    return os.O_RDWR | getattr(os, "O_BINARY", 0)


def fsync_file_best_effort(path: Path) -> None:
    """Best-effort flush of one file's data to stable storage.

    Parameters
    ----------
    path : Path
        The file to flush. An open or fsync failure is ignored.
    """

    _fsync_fd_for_path(str(path), _file_fsync_flags())


def fsync_parent_best_effort(directory: Path) -> None:
    """Best-effort fsync of a directory so a rename or create durably lands.

    Parameters
    ----------
    directory : Path
        The directory whose entries to flush. An open or fsync failure is
        ignored; off POSIX, where a directory cannot be opened for fsync, the
        call does nothing.
    """

    if os.name != "posix":
        return
    _fsync_fd_for_path(str(directory), _DIRECTORY_FLAGS)


def fsync_tree_best_effort(directory: Path) -> None:
    """Best-effort fsync of the file data under a tree, plus its directories.

    Parameters
    ----------
    directory : Path
        Root of the tree. Failures on individual files or directories are
        ignored.

    Notes
    -----
    File data is flushed, not only directory entries, so a power loss right
    after a directory is promoted into place cannot leave promoted files whose
    contents were still only in the page cache. The walk is bottom-up so a
    child is durable before its parent's entry. File data is flushed on every
    platform; the directory fsync is POSIX-only because Windows has no
    directory fsync, so there the entry ordering is not guaranteed but the
    contents still are.
    """

    posix = os.name == "posix"
    file_flags = _file_fsync_flags()
    for current, _subdirs, files in os.walk(directory, topdown=False):
        for name in files:
            _fsync_fd_for_path(os.path.join(current, name), file_flags)
        if posix:
            _fsync_fd_for_path(current, _DIRECTORY_FLAGS)
