"""Cloud-sync folder detection for preference-file path warnings."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Cloud-sync folder directory names matched as whole path parts
# (case-insensitive).  A directory named "toolbox" or "Sandbox" does NOT
# match; "OneDrive" and "Dropbox" do.  Each entry is an exact part string
# after case-folding.
_SYNC_FOLDER_EXACT_PARTS: frozenset[str] = frozenset(
    {
        "onedrive",
        "icloud drive",
        "icloud",
        "dropbox",
        "box",
        "box sync",
        "google drive",
        "my drive",
    }
)

# OneDrive organisational installs mount as "OneDrive - <OrganisationName>".
# Match on the "onedrive - " prefix (case-folded) to cover all variants.
_SYNC_FOLDER_PREFIXES: tuple[str, ...] = ("onedrive - ",)


def detect_sync_folder_name(path: Path) -> str | None:
    """Return the matching cloud-sync directory name if resolved ``path`` lies under
    one, else ``None``.

    Matches exact case-folded path components (OneDrive, iCloud, Dropbox, Box, Google
    Drive), the ``"onedrive - "`` prefix, the macOS ``"Mobile Documents"`` component,
    and on Windows the ``OneDrive``/``OneDriveCommercial`` environment paths.
    """
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path

    parts = resolved.parts

    # iCloud Drive on macOS: "Mobile Documents" directory that contains a
    # "com~apple~CloudDocs" subdirectory.  Detecting the "Mobile Documents"
    # part in the path is sufficient because no other OS path uses that name.
    for _i, part in enumerate(parts):
        if part == "Mobile Documents":
            # Check whether a sibling or child is com~apple~CloudDocs.
            # The canonical shape is:
            #   ~/Library/Mobile Documents/com~apple~CloudDocs/
            # but we match on "Mobile Documents" in the path to be robust
            # to OS-version variations.
            return part

    # Whole-part match (case-insensitive).
    for part in parts:
        folded = part.casefold()
        if folded in _SYNC_FOLDER_EXACT_PARTS:
            return part
        for prefix in _SYNC_FOLDER_PREFIXES:
            if folded.startswith(prefix):
                return part

    # Windows environment-variable-based OneDrive detection.
    if sys.platform == "win32":
        for env_var in ("OneDrive", "OneDriveCommercial"):
            od_path_str = os.environ.get(env_var)
            if od_path_str:
                try:
                    od_path = Path(od_path_str).resolve()
                    if od_path in resolved.parents or od_path == resolved:
                        return od_path.name
                except (OSError, ValueError):
                    pass

    return None
