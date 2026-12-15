"""Byte counts in the words a file browser uses."""

from __future__ import annotations


def human_size(size_bytes: int) -> str:
    """Render a byte count the way a file browser does (1.2 GB, 340 MB)."""

    size = float(size_bytes)
    for unit in ("bytes", "kB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            if unit == "bytes":
                return "1 byte" if int(size) == 1 else f"{int(size)} {unit}"
            return f"{size:.1f} {unit}" if size < 10 else f"{size:.0f} {unit}"
        size /= 1000
    return f"{int(size_bytes)} bytes"


__all__ = ["human_size"]
