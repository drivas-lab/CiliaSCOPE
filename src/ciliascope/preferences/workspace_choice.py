"""First-launch workspace choice state and folder reachability check. Explicitly
supplied workspace roots count as chosen. Installation defaults do not.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.preferences.preferences_model import UserPreferences


def workspace_choice_pending(
    preferences: UserPreferences,
    *,
    explicit_workspace_root: str | Path | None,
) -> bool:
    """True until the workspace folder has been chosen."""

    return explicit_workspace_root is None and not preferences.workspace_chosen


def workspace_folder_reachable(folder: str | Path) -> bool:
    """Return whether ``folder`` exists or can be created via ``mkdir(parents=True,
    exist_ok=True)``.
    """

    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return True


__all__ = ["workspace_choice_pending", "workspace_folder_reachable"]
