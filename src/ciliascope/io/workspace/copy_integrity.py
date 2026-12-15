"""Byte-level integrity checks for copied directory trees."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from ciliascope.hashing import sha256_of_file
from ciliascope.io.workspace.durable_fs import is_link_or_reparse_stat


def require_tree_copy_integrity(
    source_root: str | Path,
    copied_root: str | Path,
    *,
    context: str,
) -> None:
    """Flush every file in ``copied_root`` and verify that ``source_root`` and
    ``copied_root`` have identical plain-file trees by relative path, byte size, and
    SHA-256.

    Raises ``ValueError`` if flushing fails, either root is not a plain directory,
    either tree contains a link, reparse point, or special entry, or any path, size,
    or digest differs.
    """

    try:
        _flush_tree_strict(Path(copied_root))
    except OSError:
        raise ValueError(f"{context} failed durable byte-integrity verification") from None
    if _tree_fingerprints(Path(source_root)) != _tree_fingerprints(Path(copied_root)):
        raise ValueError(f"{context} failed byte-integrity verification")


def _flush_tree_strict(root: Path) -> None:
    flags = (
        os.O_RDONLY
        if os.name == "posix"
        else os.O_RDWR | getattr(os, "O_BINARY", 0)
    )
    for path, _info in _plain_tree_files(root, label="copy-integrity tree").values():
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _tree_fingerprints(root: Path) -> dict[str, tuple[int, str]]:
    return {
        relative_path: (info.st_size, sha256_of_file(path))
        for relative_path, (path, info) in _plain_tree_files(
            root,
            label="copy-integrity tree",
        ).items()
    }


def _plain_tree_files(
    root: Path,
    *,
    label: str,
) -> dict[str, tuple[Path, os.stat_result]]:
    """Inventory ordinary files with one non-following stat per tree entry."""

    try:
        root_info = root.lstat()
    except FileNotFoundError:
        raise ValueError(f"{label} must be a plain directory") from None
    if not stat.S_ISDIR(root_info.st_mode) or is_link_or_reparse_stat(root_info):
        raise ValueError(f"{label} must be a plain directory")

    files: dict[str, tuple[Path, os.stat_result]] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as iterator:
            entries = sorted(iterator, key=lambda entry: entry.name)
        directories: list[Path] = []
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if is_link_or_reparse_stat(info):
                raise ValueError(f"{label} contains a link or reparse point")
            path = Path(entry.path)
            if stat.S_ISREG(info.st_mode):
                files[path.relative_to(root).as_posix()] = (path, info)
            elif stat.S_ISDIR(info.st_mode):
                directories.append(path)
            else:
                raise ValueError(f"{label} contains a non-ordinary entry")
        pending.extend(reversed(directories))
    return dict(sorted(files.items()))


__all__ = ["require_tree_copy_integrity"]
