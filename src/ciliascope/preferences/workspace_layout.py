"""Headless planning for annotator install and workspace roots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


_WORKSPACE_DIR_NAME = "Workspace"
_CILIASCOPE_HOME_NAME = "CiliaSCOPE"

# An extracted release directory is named after its assembly candidate id,
# ``ciliascope-<tag>-<rev>``; the folder that holds it is the CiliaSCOPE home.
# Releases through 0.2.3 extracted to ``annotator-<tag>-<rev>``, and an update
# replaces an install's contents without renaming its folder, so a current
# install can still sit in a folder of that name.
_INSTALL_ROOT_PREFIXES = ("ciliascope-", "annotator-")

INSTALL_OWNED_NAMES = frozenset(
    {
        ".ciliascope-pending-update",
        ".ciliascope-stage-tmp",
        ".ciliascope-update-candidates",
        ".pixi",
        "ANNOTATING.md",
        "PLATFORM.txt",
        "SHA256SUMS",
        "Start CiliaSCOPE.bat",
        "Start CiliaSCOPE.command",
        "pixi.lock",
        "pixi.lock.bak",
        "pixi.toml",
        "pixi.toml.bak",
        "wheels",
        "wheels.bak",
    }
)

_INSTALL_MARKER_NAMES = frozenset(
    {
        ".ciliascope-pending-update",
        ".pixi",
        "ANNOTATING.md",
        "PLATFORM.txt",
        "Start CiliaSCOPE.bat",
        "Start CiliaSCOPE.command",
        "pixi.lock",
        "pixi.toml",
    }
)


@dataclass(frozen=True)
class WorkspaceLayoutPlan:
    """Pure decision record for workspace layout startup handling."""

    explicit_workspace_root: Path | None
    persisted_workspace_root: Path | None
    install_root: Path | None
    home: Path
    ciliascope_home: Path
    workspace_root: Path


def _path(path: Path | str) -> Path:
    return Path(path).expanduser()


def _default_ciliascope_home(home: Path | str) -> Path:
    return _path(home) / _CILIASCOPE_HOME_NAME


def is_install_root(path: Path) -> bool:
    """Return true when ``path`` looks like an annotator install directory."""

    root = _path(path)
    return any((root / marker).exists() for marker in _INSTALL_MARKER_NAMES)


def ciliascope_home_for_install(install_root: Path | None, home: Path) -> Path:
    """Return the visible CiliaSCOPE container for an install root."""

    default_home = _default_ciliascope_home(home)
    if install_root is None:
        return default_home

    install = _path(install_root)
    if install == default_home or install.is_relative_to(default_home):
        return default_home
    if install.name.startswith(_INSTALL_ROOT_PREFIXES):
        return install.parent
    if install.name == _CILIASCOPE_HOME_NAME:
        return install
    return default_home


def preferred_workspace_root(install_root: Path | None, home: Path) -> Path:
    """Return the default mutable workspace root for this installation."""

    return ciliascope_home_for_install(install_root, home) / _WORKSPACE_DIR_NAME


def normalize_workspace_choice(path: Path, *, home: Path | None = None) -> Path:
    """Redirect install-directory selections to the visible ``Workspace/``."""

    chosen = _path(path)
    user_home = _path(home) if home is not None else Path.home()
    if chosen == _default_ciliascope_home(user_home):
        return _workspace_child_of(chosen)
    if is_install_root(chosen):
        return preferred_workspace_root(chosen, user_home)
    return chosen


def normalize_workspace_child_choice(
    path: Path,
    *,
    child_name: str,
    home: Path | None = None,
) -> Path:
    """Redirect paths under ~/CiliaSCOPE into Workspace/. Selecting the home, workspace
    root or install root itself also appends child_name.
    """

    chosen = _path(path)
    user_home = _path(home) if home is not None else Path.home()
    ciliascope_home = _default_ciliascope_home(user_home)
    workspace_root = _workspace_child_of(ciliascope_home)
    if chosen == workspace_root or chosen == ciliascope_home:
        return workspace_root / child_name
    if chosen.is_relative_to(workspace_root):
        return chosen
    if chosen.is_relative_to(ciliascope_home):
        return workspace_root / chosen.relative_to(ciliascope_home)

    workspace_choice = normalize_workspace_choice(chosen, home=user_home)
    if workspace_choice != chosen:
        return workspace_choice / child_name
    return chosen


def _workspace_child_of(path: Path) -> Path:
    return path / _WORKSPACE_DIR_NAME


def plan_workspace_layout(
    explicit_workspace_root: Path | None,
    persisted_workspace_root: Path | None,
    install_root: Path | None,
    home: Path,
) -> WorkspaceLayoutPlan:
    """Resolve ``workspace_root`` and ``ciliascope_home`` from explicit, persisted, and
    install roots without touching the filesystem, redirecting ``~/CiliaSCOPE`` or
    install roots to ``Workspace/``.
    """

    user_home = _path(home)
    install = _path(install_root) if install_root is not None else None
    ciliascope_home = _default_ciliascope_home(user_home)

    explicit = _path(explicit_workspace_root) if explicit_workspace_root is not None else None
    persisted = (
        _path(persisted_workspace_root)
        if persisted_workspace_root is not None
        else None
    )

    if explicit is not None:
        workspace_root = normalize_workspace_choice(explicit, home=user_home)
    elif persisted is not None:
        if persisted == _workspace_child_of(ciliascope_home):
            workspace_root = persisted
        elif persisted == ciliascope_home or is_install_root(persisted):
            workspace_root = _workspace_child_of(ciliascope_home)
        else:
            workspace_root = persisted
    else:
        workspace_root = preferred_workspace_root(install, user_home)

    layout_home = (
        workspace_root.parent
        if workspace_root.name == _WORKSPACE_DIR_NAME
        else ciliascope_home_for_install(install, user_home)
    )
    return WorkspaceLayoutPlan(
        explicit_workspace_root=explicit,
        persisted_workspace_root=persisted,
        install_root=install,
        home=user_home,
        ciliascope_home=layout_home,
        workspace_root=workspace_root,
    )


__all__ = [
    "INSTALL_OWNED_NAMES",
    "WorkspaceLayoutPlan",
    "ciliascope_home_for_install",
    "is_install_root",
    "normalize_workspace_choice",
    "normalize_workspace_child_choice",
    "plan_workspace_layout",
    "preferred_workspace_root",
]
