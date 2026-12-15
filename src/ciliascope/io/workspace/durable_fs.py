"""Required filesystem primitives for crash-safe recovery authority.

Unlike the best-effort atomic writers of :mod:`ciliascope.io.atomic`, this
module fails closed: callers may report a recovery generation as durable only
after every operation required by the active platform has succeeded. On
POSIX that is ``fsync`` of files and directories with ``rename``; on Windows,
``FlushFileBuffers`` on a writable handle and ``MoveFileExW`` with
write-through, a rename refused while another program reads the folder being
repeated briefly (:class:`WindowsDurabilityBackend`).
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import stat
import string
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


WORKSPACE_FOLDER = "workspace folder"
"""The kind of folder a refused rename is said to be in, unless the writer names another."""


def rename_refused_sentence(
    *,
    state_left: str | None = None,
    will_be_repeated: bool = False,
    in_use_known: bool = True,
    folder: str = WORKSPACE_FOLDER,
) -> str:
    """What a person is told, in one sentence, when Windows went on refusing a rename.

    The rename is the last step of each write, so what the write was
    replacing is normally still whole and the sentence says nothing was
    changed.

    Parameters
    ----------
    state_left : str | None
        What a writer that could not leave things as they were left, a
        clause without a full stop, said in place of "Nothing was changed".
    will_be_repeated : bool
        For a save the application repeats by itself: the sentence says it
        will be tried again instead of asking the person to try again.
    in_use_known : bool
        True when the cause is known to be another process with something
        inside the folder open ("sharing violation"), and the sentence says
        so. False when Windows answered "access denied", which the same cause
        gives, as do permissions and read-only drives; the checks Windows
        allows found neither of the latter, but the sentence says only what
        Windows answered and names the likely cause as one to look for.
    folder : str
        The kind of folder written to ("workspace folder", "export folder"),
        so the person looks for the other program in the right place.

    Returns
    -------
    str
        The sentence, ending with a full stop.
    """

    state = state_left or "Nothing was changed"
    state = state[:1].lower() + state[1:]
    ending = "it will be tried again." if will_be_repeated else "try again."
    if in_use_known:
        cause = (
            f"another program is reading the {folder} (a sync or backup program, "
            "for example)"
        )
    else:
        cause = (
            f"Windows denied access to the {folder}, most likely because another program "
            "(a sync or backup program, for example) has a file in it open"
        )
    return f"{cause}, so {state}; {ending}"


def access_denied_sentence(cause: str, path: Path, *, folder: str = WORKSPACE_FOLDER) -> str:
    """The sentence for a rename Windows refused for a cause that waiting does not cure.

    Parameters
    ----------
    cause : str
        What the backend found: ``"read_only_volume"``,
        ``"no_permission_to_move"`` or ``"no_permission_to_add"``; any other
        value is given the ``"no_permission_to_add"`` sentence.
    path : Path
        The entry or folder the refusal concerns, named in the sentence.
    folder : str
        As for :func:`rename_refused_sentence`.

    Returns
    -------
    str
        The sentence, saying nothing was changed and what to do instead.
    """

    if cause == "read_only_volume":
        return (
            f"the drive that holds {path} is read-only, so nothing was changed; choose "
            f"another {folder} on a drive you can write to."
        )
    if cause == "no_permission_to_move":
        return (
            f"Windows does not allow this account to move or rename {path} (the folder's "
            "permissions, or a share opened read-only, refuse it), so nothing was changed; "
            f"ask whoever manages the folder for write access, or choose another {folder}."
        )
    return (
        f"Windows does not allow this account to add anything to {path} (the folder's "
        "permissions, or a share opened read-only, refuse it), so nothing was changed; "
        f"ask whoever manages the folder for write access, or choose another {folder}."
    )


RENAME_REFUSED_WHILE_IN_USE = rename_refused_sentence()
RENAME_REFUSED_WILL_BE_REPEATED = rename_refused_sentence(will_be_repeated=True)


class DurabilityCapabilityError(OSError):
    """A required filesystem capability failed for ``path``.

    The message is a sentence for the person at the screen when one of
    ``refused_while_in_use`` or ``refusal_cause`` is set, and ``technical``
    otherwise; with a sentence, ``technical`` is also added as a note on the
    error, which a logged traceback prints.

    Attributes
    ----------
    capability : str
        The capability that failed (``"file_flush"``,
        ``"atomic_same_filesystem_replace"``, ``"exclusive_lock"``, ...).
    path : Path
        Where it failed.
    native_error_code : int | None
        The operating system's error code, when there is one.
    detail : str | None
        The operating system's text or the reason found.
    refused_while_in_use : bool
        True when Windows refused a rename on every attempt the backend makes
        with "sharing violation", or with "access denied" where nothing else
        that gives that answer was found: what a handle another process holds
        open inside the renamed folder causes. The message is then
        :func:`rename_refused_sentence`.
    in_use_known : bool
        False in the second of those cases, where that cause is likely but
        not established.
    state_left : str | None
        What that sentence says in place of "Nothing was changed" when the
        writer could not leave things as they were.
    refusal_cause : str | None
        Set instead of ``refused_while_in_use`` when Windows refused for a
        cause that waiting does not cure; the message is then
        :func:`access_denied_sentence`.
    refusal_path : Path
        The entry or folder that refusal concerns; ``path`` when not given.
    folder : str
        The kind of folder the rename was in, as both sentences name it; a
        writer outside the workspace raises a copy that names its own
        (:func:`naming_folder`).
    technical : str
        The capability, path, native code and detail, for the log.
    """

    def __init__(
        self,
        capability: str,
        path: Path,
        *,
        native_error_code: int | None = None,
        detail: str | None = None,
        refused_while_in_use: bool = False,
        in_use_known: bool = True,
        state_left: str | None = None,
        refusal_cause: str | None = None,
        refusal_path: Path | None = None,
        folder: str = WORKSPACE_FOLDER,
    ) -> None:
        self.capability = capability
        self.path = Path(path)
        self.native_error_code = native_error_code
        self.detail = detail
        self.refused_while_in_use = refused_while_in_use
        self.in_use_known = in_use_known
        self.state_left = state_left
        self.refusal_cause = refusal_cause
        self.refusal_path = Path(refusal_path) if refusal_path is not None else self.path
        self.folder = folder
        refusal_sentence = (
            access_denied_sentence(refusal_cause, self.refusal_path, folder=folder)
            if refusal_cause
            else None
        )
        suffix = f": {detail}" if detail else ""
        if native_error_code is not None:
            suffix = f" (native error {native_error_code}){suffix}"
        self.technical = (
            f"required filesystem capability {capability!r} failed for {self.path}{suffix}"
        )
        sentence = (
            rename_refused_sentence(
                state_left=state_left, in_use_known=in_use_known, folder=folder
            )
            if refused_while_in_use
            else refusal_sentence
        )
        if sentence:
            # The text a surface shows is the sentence alone; the capability,
            # path and Windows code go with the error into the log, where a
            # traceback prints its notes.
            super().__init__(sentence)
            self.add_note(self.technical)
        else:
            super().__init__(self.technical)


def naming_folder(error: DurabilityCapabilityError, folder: str) -> DurabilityCapabilityError:
    """A copy of ``error`` whose sentence names ``folder`` as the folder the rename was in.

    For a writer whose renames happen outside the workspace (a sample
    package written to an export folder), so the person is sent to the
    folder another program has open rather than to the workspace.

    Parameters
    ----------
    error : DurabilityCapabilityError
        The error raised by the rename.
    folder : str
        The kind of folder to name, such as ``"export folder"``.

    Returns
    -------
    DurabilityCapabilityError
        The copy, with ``error`` as its ``__cause__``, for the log.
    """

    copy = DurabilityCapabilityError(
        error.capability,
        error.path,
        native_error_code=error.native_error_code,
        detail=error.detail,
        refused_while_in_use=error.refused_while_in_use,
        in_use_known=error.in_use_known,
        state_left=error.state_left,
        refusal_cause=error.refusal_cause,
        refusal_path=error.refusal_path,
        folder=folder,
    )
    copy.__cause__ = error
    return copy


class DurabilityBackend(Protocol):
    """Injectable native-operation boundary for ordering and failure tests."""

    def flush_file(self, path: Path) -> None: ...

    def flush_directory(self, path: Path) -> None: ...

    def replace(self, source: Path, target: Path) -> None: ...

    def publish_no_replace(self, source: Path, target: Path) -> None: ...

    def create_directory(self, path: Path) -> None: ...

    def probe_exclusive_lock(self, path: Path) -> None: ...


@dataclass(frozen=True)
class FilesystemCapabilities:
    """Which required primitives :func:`probe_filesystem_capabilities` found working."""

    atomic_same_filesystem_replace: bool
    exclusive_lock: bool
    file_flush: bool
    durable_directory_promotion: bool


class PosixDurabilityBackend:
    """POSIX fsync, rename, and advisory-lock primitives."""

    def flush_file(self, path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def flush_directory(self, path: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def replace(self, source: Path, target: Path) -> None:
        os.replace(source, target)

    def publish_no_replace(self, source: Path, target: Path) -> None:
        os.link(source, target)

    def create_directory(self, path: Path) -> None:
        path.mkdir()

    def probe_exclusive_lock(self, path: Path) -> None:
        import fcntl

        with path.open("r+b", buffering=0) as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class WindowsDurabilityBackend:
    """Win32 write-through rename and writable-handle file flushing."""

    _MOVEFILE_REPLACE_EXISTING = 0x00000001
    _MOVEFILE_WRITE_THROUGH = 0x00000008
    _ERROR_ACCESS_DENIED = 5
    _ERROR_SHARING_VIOLATION = 32
    # Windows refuses to rename a directory while any process has a handle
    # open on something inside it, and a file while a handle on it does not
    # share deletion. A program that lists or reads the workspace folder
    # (search indexing, sync, backup, antivirus) holds such handles for
    # milliseconds at a time, so a rename refused with one of the two codes
    # above is made again after a short wait. Any other failure, and an
    # existing target where the caller forbids replacing one, is final at
    # the first call.
    #
    # The retry count and delay come from repeated renames of a directory
    # shaped like one saved generation of a 2048 x 2048 image (42 directories,
    # 108 files, 13.4 MB). A second process read the folder throughout.
    # Each refusal counted toward the number of calls needed. The wait is
    # 1 ms, the shortest sleep Windows honoured there (it took 1.5 ms). The
    # number of attempts is the most calls any refused rename needed in the
    # three recorded runs of 60 s per reader: 52, under a reader that reads
    # every file of the directory in a loop and never leaves it (the most in
    # the other two runs were 45 and 48). Under that reader 99 in 100
    # refused renames went through within 29 to 31 calls and 999 in 1000
    # within 40 to 47; under a reader that only lists, 999 in 1000 within
    # 15 to 18; a reader walking a folder of 25 generations and reading
    # every file kept a rename refused for at most 37 calls. A handle that
    # stays open, as while a sync program uploads a file, outlasts every
    # attempt. With a handle held open, 48 calls took 0.12 to 0.14 s in six
    # trials, 2.5 to 2.9 ms a call, so the 52 made here take 0.13 to
    # 0.15 s: the longest a caller waits on one rename before the error,
    # and the longest the canvas stops, since the folder package of an
    # image is renamed on the UI thread.
    _REFUSED_RENAME_WAIT_S = 0.001
    _REFUSED_RENAME_ATTEMPTS = 52

    def __init__(
        self,
        *,
        kernel32: object | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if kernel32 is None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32 = kernel32
        self._sleep = sleep
        self._move_file_ex = kernel32.MoveFileExW  # type: ignore[attr-defined]
        self._move_file_ex.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
        ]
        self._move_file_ex.restype = ctypes.c_int
        self._flush_file_buffers = getattr(kernel32, "FlushFileBuffers", None)
        if self._flush_file_buffers is not None:
            self._flush_file_buffers.argtypes = [ctypes.c_void_p]
            self._flush_file_buffers.restype = ctypes.c_int

    def flush_file(self, path: Path) -> None:
        if self._flush_file_buffers is None:
            raise DurabilityCapabilityError("file_flush", path)
        import msvcrt

        with path.open("r+b", buffering=0) as handle:
            os_handle = msvcrt.get_osfhandle(handle.fileno())
            if not self._flush_file_buffers(ctypes.c_void_p(os_handle)):
                self._raise_last_error("file_flush", path)

    def flush_directory(self, path: Path) -> None:
        # Windows cannot FlushFileBuffers on a directory handle. Directory-entry
        # durability is supplied by MoveFileExW(MOVEFILE_WRITE_THROUGH); retain
        # this boundary so transaction ordering is identical across platforms.
        if not path.is_dir():
            raise DurabilityCapabilityError(
                "durable_directory_promotion",
                path,
                detail="parent directory does not exist",
            )

    def _move_file(self, source: Path, target: Path, flags: int) -> tuple[int, bool]:
        """Rename with ``MoveFileExW``; ``(0, False)`` on success.

        On failure the first value is the native error code. A call refused
        with "access denied" or "sharing violation" is made again after
        ``_REFUSED_RENAME_WAIT_S``, up to ``_REFUSED_RENAME_ATTEMPTS`` calls
        in all; the second value is true when every one of them was refused
        that way. Any other code ends the attempts at once. Each call either
        moves the whole entry or moves nothing, so repeating it changes
        nothing about what a failure leaves on disk.
        """

        refused = (self._ERROR_ACCESS_DENIED, self._ERROR_SHARING_VIOLATION)
        error_code = 0
        for attempt in range(self._REFUSED_RENAME_ATTEMPTS):
            if attempt:
                self._sleep(self._REFUSED_RENAME_WAIT_S)
            if self._move_file_ex(str(source), str(target), flags):
                return 0, False
            error_code = ctypes.get_last_error()
            if error_code not in refused:
                return error_code, False
        return error_code, True

    # What a refused rename's "access denied" is checked against, once every
    # attempt was refused: whether the drive is read-only, whether this
    # account may move the entry at all (opening it for deletion, which a
    # rename needs), and whether it may add an entry to the folder the
    # rename goes into. Opening the entry for deletion while another
    # program holds it without sharing deletion gives "sharing violation",
    # which establishes that cause. When every check passes, a handle
    # another program holds on something inside the folder is the cause
    # left, but Windows gives no way to see it.
    _DELETE = 0x00010000
    _FILE_ADD_FILE = 0x0002
    _FILE_ADD_SUBDIRECTORY = 0x0004
    _FILE_SHARE_ALL = 0x00000007
    _OPEN_EXISTING = 3
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_READ_ONLY_VOLUME = 0x00080000
    _ERROR_WRITE_PROTECT = 19

    def _can_open(self, path: Path, access: int) -> int:
        """0 when ``path`` opens with ``access``, else the Windows error code (-1 if unknown)."""

        create = getattr(self._kernel32, "CreateFileW", None)
        close = getattr(self._kernel32, "CloseHandle", None)
        if create is None or close is None:
            return -1
        create.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        create.restype = ctypes.c_void_p
        close.argtypes = [ctypes.c_void_p]
        close.restype = ctypes.c_int
        handle = create(
            str(path),
            access,
            self._FILE_SHARE_ALL,
            None,
            self._OPEN_EXISTING,
            self._FILE_FLAG_BACKUP_SEMANTICS,
            None,
        )
        if handle is None or handle == ctypes.c_void_p(-1).value:
            return ctypes.get_last_error() or -1
        close(handle)
        return 0

    def _on_read_only_volume(self, path: Path) -> bool:
        volume_path = getattr(self._kernel32, "GetVolumePathNameW", None)
        volume_information = getattr(self._kernel32, "GetVolumeInformationW", None)
        if volume_path is None or volume_information is None:
            return False
        root = ctypes.create_unicode_buffer(1024)
        volume_path.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        volume_path.restype = ctypes.c_int
        if not volume_path(str(path), root, len(root)):
            return False
        flags = ctypes.c_uint32(0)
        volume_information.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_wchar_p,
            ctypes.c_uint32,
        ]
        volume_information.restype = ctypes.c_int
        if not volume_information(root.value, None, 0, None, None, ctypes.byref(flags), None, 0):
            return False
        return bool(flags.value & self._FILE_READ_ONLY_VOLUME)

    def _access_denied_cause(self, source: Path, target: Path) -> str | None:
        """Why every attempt to move ``source`` to ``target`` was "access denied", if known.

        ``"read_only_volume"``, ``"no_permission_to_move"``,
        ``"no_permission_to_add"`` or ``"in_use"``; ``None`` when none of
        these could be established.
        """

        if self._on_read_only_volume(source):
            return "read_only_volume"
        opened = self._can_open(source, self._DELETE)
        if opened == self._ERROR_SHARING_VIOLATION:
            return "in_use"
        if opened == self._ERROR_WRITE_PROTECT:
            return "read_only_volume"
        if opened == self._ERROR_ACCESS_DENIED:
            return "no_permission_to_move"
        if source != target:
            added = self._can_open(
                target.parent, self._FILE_ADD_FILE | self._FILE_ADD_SUBDIRECTORY
            )
            if added == self._ERROR_WRITE_PROTECT:
                return "read_only_volume"
            if added == self._ERROR_ACCESS_DENIED:
                return "no_permission_to_add"
        return None

    def _raise_move_error(
        self,
        capability: str,
        source: Path,
        target: Path,
        error_code: int,
        refused_every_attempt: bool,
    ) -> None:
        """Raise the error of a failed rename, saying what is known of its cause."""

        if refused_every_attempt and error_code == self._ERROR_ACCESS_DENIED:
            cause = self._access_denied_cause(Path(source), Path(target))
            if cause in ("read_only_volume", "no_permission_to_move", "no_permission_to_add"):
                where = Path(source) if cause == "no_permission_to_move" else Path(target).parent
                raise DurabilityCapabilityError(
                    capability,
                    target,
                    native_error_code=error_code,
                    detail=ctypes.FormatError(error_code).strip(),
                    refusal_cause=cause,
                    refusal_path=where,
                )
            raise DurabilityCapabilityError(
                capability,
                target,
                native_error_code=error_code,
                detail=ctypes.FormatError(error_code).strip(),
                refused_while_in_use=True,
                in_use_known=cause == "in_use",
            )
        self._raise_native_error(capability, target, error_code, refused_every_attempt)

    def replace(self, source: Path, target: Path) -> None:
        flags = self._MOVEFILE_REPLACE_EXISTING | self._MOVEFILE_WRITE_THROUGH
        error_code, in_use = self._move_file(source, target, flags)
        if error_code:
            self._raise_move_error(
                "atomic_same_filesystem_replace", source, target, error_code, in_use
            )

    def publish_no_replace(self, source: Path, target: Path) -> None:
        error_code, in_use = self._move_file(source, target, self._MOVEFILE_WRITE_THROUGH)
        if error_code:
            if error_code in {80, 183}:
                raise FileExistsError(error_code, ctypes.FormatError(error_code), target)
            self._raise_move_error(
                "atomic_no_replace_publication", source, target, error_code, in_use
            )

    def create_directory(self, path: Path) -> None:
        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{path.name}.mkdir-",
                dir=path.parent,
            )
        )
        try:
            error_code, in_use = self._move_file(
                temporary,
                path,
                self._MOVEFILE_WRITE_THROUGH,
            )
            if error_code:
                if error_code in {80, 183}:
                    raise FileExistsError(error_code, ctypes.FormatError(error_code), path)
                self._raise_move_error(
                    "durable_directory_promotion", temporary, path, error_code, in_use
                )
        finally:
            if temporary.exists():
                temporary.rmdir()

    def probe_exclusive_lock(self, path: Path) -> None:
        import msvcrt

        with path.open("r+b", buffering=0) as handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

    @staticmethod
    def _raise_last_error(capability: str, path: Path) -> None:
        error_code = ctypes.get_last_error()
        raise DurabilityCapabilityError(
            capability,
            path,
            native_error_code=error_code,
            detail=ctypes.FormatError(error_code).strip(),
        )

    @staticmethod
    def _raise_native_error(
        capability: str,
        path: Path,
        error_code: int,
        refused_while_in_use: bool,
    ) -> None:
        raise DurabilityCapabilityError(
            capability,
            path,
            native_error_code=error_code,
            detail=ctypes.FormatError(error_code).strip(),
            refused_while_in_use=refused_while_in_use,
        )


def _native_backend() -> DurabilityBackend:
    if sys.platform == "win32":
        return WindowsDurabilityBackend()
    return PosixDurabilityBackend()


def _backend_or_native(backend: DurabilityBackend | None) -> DurabilityBackend:
    return backend if backend is not None else _native_backend()


def is_link_or_reparse_stat(info: os.stat_result) -> bool:
    """Whether an ``lstat`` result describes a symlink or a Windows reparse point.

    Junctions and other reparse points are not symlinks to ``os.path``, yet
    they redirect a path outside the tree that holds it, so every check that
    refuses links in a data tree must refuse both.
    """

    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def is_link_or_reparse_point(path: Path) -> bool:
    """Whether ``path`` itself is a symlink or reparse point; ``False`` if absent."""

    try:
        info = Path(path).lstat()
    except FileNotFoundError:
        return False
    return is_link_or_reparse_stat(info)


def ensure_path_not_reparse_point(
    path: Path,
    *,
    capability: str = "file_flush",
) -> None:
    """Reject reparse points at ``path`` or in any existing ancestor.

    Components are inspected as written, before ``..`` is collapsed; a
    relative ``path`` is taken from the current directory.

    Parameters
    ----------
    path : Path
        The path to check; it need not exist.
    capability : str
        The capability named in the error.

    Raises
    ------
    DurabilityCapabilityError
        Naming the first component that is a symlink or reparse point.
    """

    # Inspect components before collapsing '..', which could hide a link
    # traversed by the original path.
    supplied = Path(path)
    target = supplied if supplied.is_absolute() else Path.cwd() / supplied
    current = Path(target.anchor)
    for part in target.parts[1:]:
        if part == "..":
            current = current.parent
            continue
        current /= part
        if is_link_or_reparse_point(current):
            raise DurabilityCapabilityError(
                capability,
                current,
                detail="reparse points are not valid recovery-store paths",
            )


def ensure_directory_durably(
    path: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Create missing directory components and persist each parent entry.

    Parameters
    ----------
    path : Path
        The directory to ensure.
    backend : DurabilityBackend | None
        Native operations; the platform's own when ``None``.

    Raises
    ------
    DurabilityCapabilityError
        When the path holds a reparse point, no ancestor exists, the nearest
        existing ancestor is not a directory, a component cannot be created
        or is not a directory afterwards, or a parent cannot be flushed.
    """

    target = Path(os.path.abspath(path))
    selected = _backend_or_native(backend)
    ensure_path_not_reparse_point(target, capability="durable_directory_promotion")
    missing: list[Path] = []
    current = target
    while not current.exists():
        if current.parent == current:
            raise DurabilityCapabilityError(
                "durable_directory_promotion",
                current,
                detail="filesystem anchor is unavailable",
            )
        missing.append(current)
        current = current.parent
    if not current.is_dir():
        raise DurabilityCapabilityError(
            "durable_directory_promotion",
            current,
            detail="existing ancestor is not a directory",
        )
    _required(
        "durable_directory_promotion",
        current.parent,
        lambda: selected.flush_directory(current.parent),
    )
    for directory in reversed(missing):
        try:
            selected.create_directory(directory)
        except FileExistsError:
            pass
        except DurabilityCapabilityError:
            raise
        except OSError as exc:
            raise DurabilityCapabilityError(
                "durable_directory_promotion",
                directory,
                native_error_code=getattr(exc, "winerror", None) or exc.errno,
                detail=str(exc),
            ) from exc
        ensure_path_not_reparse_point(
            directory,
            capability="durable_directory_promotion",
        )
        if not directory.is_dir():
            raise DurabilityCapabilityError(
                "durable_directory_promotion",
                directory,
                detail="created path is not a directory",
            )
        _required(
            "durable_directory_promotion",
            directory.parent,
            lambda directory=directory: selected.flush_directory(directory.parent),
        )


def _run_lock_probe_child(path: Path) -> int:
    program = r"""
import os
import sys
path = sys.argv[1]
handle = open(path, "r+b", buffering=0)
try:
    handle.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
except OSError:
    sys.exit(42)
finally:
    handle.close()
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(path)],
        check=False,
        capture_output=True,
        timeout=15,
    )
    return result.returncode


def _probe_cross_process_lock_visibility(path: Path) -> bool:
    with path.open("r+b", buffering=0) as handle:
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            blocked_while_held = _run_lock_probe_child(path) == 42
        finally:
            handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return blocked_while_held and _run_lock_probe_child(path) == 0


def _required(
    capability: str,
    path: Path,
    operation: object,
) -> None:
    try:
        operation()  # type: ignore[operator]
    except DurabilityCapabilityError:
        raise
    except OSError as exc:
        native_error_code = getattr(exc, "winerror", None) or exc.errno
        raise DurabilityCapabilityError(
            capability,
            path,
            native_error_code=native_error_code,
            detail=str(exc),
        ) from exc


def flush_file_required(
    path: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Flush one regular file or raise instead of weakening durability.

    Raises :class:`DurabilityCapabilityError` (capability ``file_flush``)
    for any failure.
    """

    target = Path(path)
    selected = _backend_or_native(backend)
    _required("file_flush", target, lambda: selected.flush_file(target))


def flush_directory_required(
    path: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Persist directory-entry changes or fail instead of weakening durability.

    On Windows, where a directory handle cannot be flushed, this only checks
    that the directory exists: the write-through renames already persisted
    its entries. Raises :class:`DurabilityCapabilityError` (capability
    ``durable_directory_promotion``) for any failure.
    """

    directory = Path(path)
    selected = _backend_or_native(backend)
    _required(
        "durable_directory_promotion",
        directory,
        lambda: selected.flush_directory(directory),
    )


def flush_tree_required(
    path: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Flush every file, then every directory from leaves to ``path``.

    Raises :class:`DurabilityCapabilityError` when ``path`` is not a real
    directory, when it or anything in it is a link or reparse point, when the
    tree cannot be listed, or when a flush fails.
    """

    root = Path(path)
    selected = _backend_or_native(backend)
    ensure_path_not_reparse_point(root)
    if not root.is_dir():
        raise DurabilityCapabilityError(
            "file_flush", root, detail="tree root must be a real directory"
        )

    files: list[Path] = []
    directories: list[Path] = [root]

    def reject_enumeration_failure(exc: OSError) -> None:
        failed_path = Path(exc.filename) if exc.filename else root
        raise DurabilityCapabilityError(
            "file_flush",
            failed_path,
            native_error_code=getattr(exc, "winerror", None) or exc.errno,
            detail=str(exc),
        ) from exc

    for current, directory_names, file_names in os.walk(
        root,
        followlinks=False,
        onerror=reject_enumeration_failure,
    ):
        current_path = Path(current)
        for directory_name in directory_names:
            directory = current_path / directory_name
            ensure_path_not_reparse_point(directory)
            directories.append(directory)
        for file_name in file_names:
            file_path = current_path / file_name
            ensure_path_not_reparse_point(file_path)
            files.append(file_path)

    for file_path in sorted(files, key=lambda candidate: str(candidate)):
        flush_file_required(file_path, backend=selected)
    for directory in sorted(
        directories,
        key=lambda candidate: (-len(candidate.parts), str(candidate)),
    ):
        _required(
            "durable_directory_promotion",
            directory,
            lambda directory=directory: selected.flush_directory(directory),
        )


def replace_file_durably(
    source: Path,
    target: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Flush ``source``, atomically replace ``target``, then persist its entry.

    Raises :class:`DurabilityCapabilityError` when any of the three steps
    fails.
    """

    source_path = Path(source)
    target_path = Path(target)
    selected = _backend_or_native(backend)
    flush_file_required(source_path, backend=selected)
    _required(
        "atomic_same_filesystem_replace",
        target_path,
        lambda: selected.replace(source_path, target_path),
    )
    _required(
        "durable_directory_promotion",
        target_path.parent,
        lambda: selected.flush_directory(target_path.parent),
    )


# A durable write puts its bytes in a hidden sibling of the file it replaces,
# named ``.<name>.tmp-<process id>-<32 hex digits>``, and renames that sibling
# into place. A write stopped between the two (the program killed, the power
# lost) leaves the sibling behind. The writer fills in the one name pattern
# below and the reader matches what each of its fields may hold, so the two
# cannot drift apart.
_TEMPORARY_FILE_NAME_PATTERN = ".{target}.tmp-{process}-{token}"
_TEMPORARY_FILE_NAME_FIELDS = {
    "target": r"(?P<target>.+)",
    "process": r"[0-9]+",
    "token": r"[0-9a-f]{32}",
}
_TEMPORARY_FILE_NAME = re.compile(
    "".join(
        re.escape(literal) + ("" if field is None else _TEMPORARY_FILE_NAME_FIELDS[field])
        for literal, field, _spec, _conversion in string.Formatter().parse(
            _TEMPORARY_FILE_NAME_PATTERN
        )
    )
)


def _temporary_file_name(target_name: str) -> str:
    """A new name for the temporary sibling of ``target_name`` that a durable write uses."""

    return _TEMPORARY_FILE_NAME_PATTERN.format(
        target=target_name,
        process=os.getpid(),
        token=uuid.uuid4().hex,
    )


def durable_write_target(name: str) -> str | None:
    """Name the file a durable write was replacing, when ``name`` is its temporary file.

    Parameters
    ----------
    name : str
        A file name, without its folder.

    Returns
    -------
    str or None
        The name of the file the write was replacing, or ``None`` when
        ``name`` is not the temporary file :func:`write_file_durably` writes.
    """

    match = _TEMPORARY_FILE_NAME.fullmatch(name)
    return None if match is None else match["target"]


def write_file_durably(
    path: Path,
    data: bytes,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Replace the file at ``path`` with ``data``, or raise without touching it.

    The bytes go to a new hidden sibling that no other writer can share
    (``.<name>.tmp-<process id>-<32 hex digits>``), which
    :func:`replace_file_durably` flushes and renames into place. On any
    failure the sibling is removed and the error propagates.

    Parameters
    ----------
    path : Path
        The file to replace or create.
    data : bytes
        Its new contents.
    backend : DurabilityBackend | None
        Native operations; the platform's own when ``None``.

    Raises
    ------
    DurabilityCapabilityError
        When the flush, the replace or the directory flush fails.
    OSError
        When the sibling cannot be created or written.
    """

    target = Path(path)
    temporary = target.parent / _temporary_file_name(target.name)
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
        replace_file_durably(temporary, target, backend=backend)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def publish_file_durably(
    source: Path,
    target: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Publish a prepared file atomically without replacing any existing entry.

    The caller owns ``source`` and must clean it up if it remains. Windows
    consumes it with a write-through rename; POSIX retains its hard link until
    caller cleanup. A metadata rename may pass its live source only after a
    durable journal and verified original-byte backup make that move resumable.
    Never pass an unbacked original payload as ``source``.

    Raises
    ------
    FileExistsError
        When ``target`` already exists.
    DurabilityCapabilityError
        When either path holds a reparse point, or the flush, publication or
        a parent-directory flush fails.
    """
    source_path, target_path = Path(source), Path(target)
    ensure_path_not_reparse_point(source_path)
    ensure_path_not_reparse_point(target_path, capability="atomic_no_replace_publication")
    selected = _backend_or_native(backend)
    flush_file_required(source_path, backend=selected)
    try:
        selected.publish_no_replace(source_path, target_path)
    except FileExistsError:
        raise
    except DurabilityCapabilityError:
        raise
    except OSError as exc:
        raise DurabilityCapabilityError(
            "atomic_no_replace_publication", target_path,
            native_error_code=getattr(exc, "winerror", None) or exc.errno,
            detail=str(exc),
        ) from exc
    flush_directory_required(target_path.parent, backend=selected)
    if source_path.parent != target_path.parent:
        flush_directory_required(source_path.parent, backend=selected)


def promote_tree_durably(
    source: Path,
    target: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Promote a flushed tree and persist removal/addition in both parents.

    Raises :class:`DurabilityCapabilityError` when ``target`` already exists
    (a promoted tree is never replaced) or when the rename or a parent flush
    fails.
    """

    source_path = Path(source)
    target_path = Path(target)
    selected = _backend_or_native(backend)
    if target_path.exists():
        raise DurabilityCapabilityError(
            "atomic_same_filesystem_replace",
            target_path,
            detail="immutable promotion target already exists",
        )
    _required(
        "atomic_same_filesystem_replace",
        target_path,
        lambda: selected.replace(source_path, target_path),
    )
    parents = [source_path.parent]
    if target_path.parent != source_path.parent:
        parents.append(target_path.parent)
    for parent in parents:
        _required(
            "durable_directory_promotion",
            parent,
            lambda parent=parent: selected.flush_directory(parent),
        )


def move_tree_durably(
    source: Path,
    target: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> None:
    """Move a tree and persist removal/addition in both parent directories.

    Unlike :func:`promote_tree_durably`, an existing ``target`` is not
    checked for first; the platform's replacing rename decides. Raises
    :class:`DurabilityCapabilityError` when the rename or a parent flush
    fails.
    """

    source_path = Path(source)
    target_path = Path(target)
    selected = _backend_or_native(backend)
    _required(
        "atomic_same_filesystem_replace",
        target_path,
        lambda: selected.replace(source_path, target_path),
    )
    parents = [source_path.parent]
    if target_path.parent != source_path.parent:
        parents.append(target_path.parent)
    for parent in parents:
        _required(
            "durable_directory_promotion",
            parent,
            lambda parent=parent: selected.flush_directory(parent),
        )


def probe_filesystem_capabilities(
    workspace_root: Path,
    *,
    backend: DurabilityBackend | None = None,
) -> FilesystemCapabilities:
    """Exercise required primitives in a scratch folder beneath ``workspace_root``.

    The primitives run in a hidden ``.durability-probe-*`` folder that is
    removed afterwards; nothing else under ``workspace_root`` is touched,
    though ``workspace_root`` itself is created when missing. A primitive
    that fails with ``OSError`` is reported as unavailable rather than
    raised; failing to set up the scratch folder still raises.

    Parameters
    ----------
    workspace_root : Path
        The working folder whose file system is probed.
    backend : DurabilityBackend | None
        Native operations. With ``None`` the platform's own are used, the
        replace is checked by reading the result back, and the lock is
        checked from a second process; with an injected backend each probe
        only has to return.

    Returns
    -------
    FilesystemCapabilities
        Which of file flush, atomic replace, exclusive lock and durable
        directory promotion succeeded.
    """

    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)
    selected = _backend_or_native(backend)
    probe_root = Path(tempfile.mkdtemp(prefix=".durability-probe-", dir=root))
    results = {
        "atomic_same_filesystem_replace": False,
        "exclusive_lock": False,
        "file_flush": False,
        "durable_directory_promotion": False,
    }
    try:
        flush_path = probe_root / "flush.bin"
        flush_path.write_bytes(b"flush")
        try:
            selected.flush_file(flush_path)
        except (OSError, DurabilityCapabilityError):
            pass
        else:
            results["file_flush"] = True

        replace_source = probe_root / "replace-source"
        replace_target = probe_root / "replace-target"
        replace_source.write_bytes(b"new")
        replace_target.write_bytes(b"old")
        try:
            selected.replace(replace_source, replace_target)
        except (OSError, DurabilityCapabilityError):
            pass
        else:
            results["atomic_same_filesystem_replace"] = (
                replace_target.read_bytes() == b"new" if backend is None else True
            )

        lock_path = probe_root / "edit.lock"
        lock_path.write_bytes(b"0")
        try:
            if backend is None:
                visible = _probe_cross_process_lock_visibility(lock_path)
                if not visible:
                    raise DurabilityCapabilityError("exclusive_lock", lock_path)
            else:
                selected.probe_exclusive_lock(lock_path)
        except (OSError, DurabilityCapabilityError):
            pass
        else:
            results["exclusive_lock"] = True

        tree_source = probe_root / ".tmp-tree"
        tree_target = probe_root / "tree"
        tree_source.mkdir()
        try:
            selected.replace(tree_source, tree_target)
            selected.flush_directory(probe_root)
        except (OSError, DurabilityCapabilityError):
            pass
        else:
            results["durable_directory_promotion"] = True
    finally:
        shutil.rmtree(probe_root, ignore_errors=True)

    return FilesystemCapabilities(**results)


__all__ = [
    "access_denied_sentence",
    "RENAME_REFUSED_WHILE_IN_USE",
    "RENAME_REFUSED_WILL_BE_REPEATED",
    "WORKSPACE_FOLDER",
    "DurabilityBackend",
    "DurabilityCapabilityError",
    "FilesystemCapabilities",
    "WindowsDurabilityBackend",
    "durable_write_target",
    "ensure_directory_durably",
    "ensure_path_not_reparse_point",
    "flush_directory_required",
    "flush_file_required",
    "flush_tree_required",
    "is_link_or_reparse_point",
    "is_link_or_reparse_stat",
    "move_tree_durably",
    "naming_folder",
    "probe_filesystem_capabilities",
    "promote_tree_durably",
    "publish_file_durably",
    "rename_refused_sentence",
    "replace_file_durably",
]
