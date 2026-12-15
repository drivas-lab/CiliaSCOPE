"""Cheap filesystem fingerprints (relative path, byte size, ``mtime_ns``) for caching
reads of a sample-package directory while its files remain unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path


def package_file_record(package_dir: str | Path) -> tuple | None:
    """Return sorted ``(relative_path, size_bytes, mtime_ns)`` triples for every file
    under ``package_dir``, or ``None`` if the directory cannot be listed or holds no
    files.

    Follows symlinked subdirectories, visiting each resolved target directory at most
    once.
    """

    entries: list[tuple[str, int, int]] = []
    pending = [""]
    linked_dirs_seen: set[str] = set()
    try:
        while pending:
            relative_dir = pending.pop()
            # A directory listing carries each file's size and modification
            # time on Windows, so this costs one listing per directory there
            # rather than one call per file.
            with os.scandir(os.path.join(package_dir, relative_dir)) as listing:
                for entry in listing:
                    relative = os.path.join(relative_dir, entry.name)
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(relative)
                        continue
                    if entry.is_symlink() and entry.is_dir():
                        # A linked directory's files are read as the package's,
                        # so they are listed too; each link target once.
                        target = os.path.realpath(entry.path)
                        if target not in linked_dirs_seen:
                            linked_dirs_seen.add(target)
                            pending.append(relative)
                        continue
                    status = entry.stat()
                    entries.append((relative, status.st_size, status.st_mtime_ns))
    except OSError:
        return None
    if not entries:
        return None
    return tuple(sorted(entries))
