"""Checks on the live install a standalone update replaces, and on the install it leaves.

:func:`plan_install_upgrade` confirms, before anything changes on disk, that
the live install is a cut CiliaSCOPE release of a supported platform older
than the candidate, and that the candidate's ownership table names only files
the update may replace. :func:`verify_promoted_install` runs in the promoted
environment and confirms the launcher's transaction record names the
candidate. Every refusal raises :class:`InstallUpgradeError`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml
from packaging.version import InvalidVersion, Version
from ciliascope.io.yaml_files import read_yaml_document


class InstallUpgradeError(RuntimeError):
    """Raised when an existing install cannot be updated safely."""


@dataclass(frozen=True)
class InstalledRelease:
    root: Path
    platform: str
    version: str
    owned_targets: tuple[Path, ...]
    protected_paths: tuple[Path, ...]


@dataclass(frozen=True)
class BootstrapResult:
    status: Literal["updated", "rolled_back", "recovery_failed"]
    live_root: Path
    prior_version: str
    candidate_id: str


_REQUIRED_INSTALL_MARKERS = (
    "pixi.toml",
    "pixi.lock",
    "PLATFORM.txt",
    "Start CiliaSCOPE.command",
    "Start CiliaSCOPE.bat",
)
_DEFAULT_PROTECTED = ("Workspace", "packages", "working-annotations", "exports")
_SUPPORTED_PLATFORMS = frozenset({"windows-amd64", "darwin-arm64"})
# The Pixi project a cut bundle's manifest names; the release script pins its
# workspace version to the release.
_PIXI_PROJECT = "ciliascope"


def _platform_metadata(path: Path) -> tuple[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InstallUpgradeError(f"cannot read platform marker {path}: {exc}") from exc
    release_field = re.search(r"(?m)^Release:\s*v?(\S+)\s*$", text)
    published_heading = re.search(
        r"(?m)^Annotator release v(\S+)\s*$",
        text,
    )
    platform = re.search(r"(?m)^Platform:\s*(\S+)\s*$", text)
    versions = {
        match.group(1)
        for match in (release_field, published_heading)
        if match is not None
    }
    if len(versions) != 1 or platform is None:
        raise InstallUpgradeError(
            f"incomplete or conflicting release version/platform marker: {path}"
        )
    return versions.pop(), platform.group(1)


def _validate_manifest_identity(path: Path, *, root: Path, release_version: str) -> None:
    """Confirm the install manifest is the one a cut of the release its marker names carries.

    A cut bundle's manifest names the ``ciliascope`` project at the release
    version. A manifest naming any other project or version is an install
    this updater does not replace, and the refusal says what the manifest
    holds and to install the current release fresh.
    """
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InstallUpgradeError(f"cannot read the install manifest {path}: {exc}") from exc
    workspace = data.get("workspace", {})
    name = workspace.get("name")
    version = workspace.get("version")
    if name != _PIXI_PROJECT or version != release_version:
        raise InstallUpgradeError(
            f"The install at {root} names project {name!r} at version {version!r} in "
            f"its pixi.toml, not the {_PIXI_PROJECT!r} release {release_version} its "
            "PLATFORM.txt names, so this update cannot replace it; install the current "
            "release fresh."
        )


def _parse_release_version(text: str, *, role: str) -> Version:
    try:
        return Version(text)
    except InvalidVersion as exc:
        raise InstallUpgradeError(f"{role} release version is not a version: {text!r}") from exc


def _owned_names(candidate_root: Path) -> tuple[str, ...]:
    authority = candidate_root / "owned-targets.yaml"
    try:
        payload = read_yaml_document(authority)
        names = payload["owned_targets"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise InstallUpgradeError(f"invalid ownership authority {authority}: {exc}") from exc
    if not isinstance(names, list) or not names or not all(isinstance(v, str) for v in names):
        raise InstallUpgradeError(f"invalid owned_targets in {authority}")
    if len(names) != len(set(names)):
        raise InstallUpgradeError("ownership authority contains duplicate targets")
    for name in names:
        pure = PurePosixPath(name)
        if pure.is_absolute() or "\\" in name or ".." in pure.parts or name in {"", "."}:
            raise InstallUpgradeError(f"unsafe owned target: {name}")
    return tuple(names)


def _require_marker(root: Path, marker: str) -> None:
    if not (root / marker).is_file():
        raise InstallUpgradeError(f"install marker is missing: {marker}")


def plan_install_upgrade(
    explicit_root: Path | None,
    *,
    candidate_root: Path,
    platform: str,
    preserve_roots: tuple[Path, ...] = (),
    candidate_roots: tuple[Path, ...] = (),
) -> InstalledRelease:
    """Validate an exact existing install without discovering or mutating roots."""
    if explicit_root is None:
        raise InstallUpgradeError("an explicit install root is required")
    if len(candidate_roots) != 1:
        raise InstallUpgradeError("more than one candidate root was supplied")
    root = explicit_root.resolve(strict=True)
    candidate = candidate_root.resolve(strict=True)
    if candidate_roots[0].resolve(strict=True) != candidate:
        raise InstallUpgradeError("candidate root does not match the selected candidate")
    # The release marker and manifest are read before the launchers, so an
    # install of another line is named for what it is even when its launchers
    # differ.
    _require_marker(root, "PLATFORM.txt")
    _require_marker(root, "pixi.toml")
    marker_version, installed_platform = _platform_metadata(root / "PLATFORM.txt")
    _validate_manifest_identity(root / "pixi.toml", root=root, release_version=marker_version)
    for marker in _REQUIRED_INSTALL_MARKERS:
        _require_marker(root, marker)
    candidate_version, candidate_platform = _platform_metadata(candidate / "PLATFORM.txt")
    installed = _parse_release_version(marker_version, role="installed")
    offered = _parse_release_version(candidate_version, role="candidate")
    if offered <= installed:
        raise InstallUpgradeError(
            f"candidate release {candidate_version} is not newer than the installed "
            f"release {marker_version}"
        )
    if platform not in _SUPPORTED_PLATFORMS:
        raise InstallUpgradeError(f"unsupported annotator platform: {platform}")
    if installed_platform != platform or candidate_platform != platform:
        raise InstallUpgradeError(
            "platform mismatch: "
            f"installed={installed_platform}, candidate={candidate_platform}, "
            f"requested={platform}"
        )
    names = _owned_names(candidate)
    for name in names:
        if PurePosixPath(name).parts[:1] in {
            ("Workspace",),
            ("packages",),
            ("working-annotations",),
            ("exports",),
        }:
            raise InstallUpgradeError(f"ownership includes protected path: {name}")
    protected = tuple(
        dict.fromkeys(
            [(root / name).resolve(strict=False) for name in _DEFAULT_PROTECTED]
            + [Path(path).resolve(strict=False) for path in preserve_roots]
        )
    )
    owned = tuple(root / PurePosixPath(name) for name in names)
    for name, target in zip(names, owned, strict=True):
        resolved = target.resolve(strict=False)
        if any(resolved.is_relative_to(boundary) for boundary in protected):
            raise InstallUpgradeError(f"owned target resolves through a protected path: {name}")
    return InstalledRelease(root, platform, marker_version, owned, protected)


# Written into the live install root by the desktop launcher while it promotes
# a candidate; records the candidate id and the version it replaced.
BOOTSTRAP_STATE_FILENAME = ".ciliascope-bootstrap-state.yaml"


def verify_promoted_install(explicit_root: Path, candidate_id: str) -> BootstrapResult:
    """Verify transaction state from the newly installed live environment."""
    root = explicit_root.resolve(strict=True)
    state_path = root / BOOTSTRAP_STATE_FILENAME
    try:
        state = read_yaml_document(state_path)
        recorded_id = state["candidate_id"]
        prior_version = state["prior_version"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise InstallUpgradeError(f"invalid bootstrap state {state_path}: {exc}") from exc
    if recorded_id != candidate_id:
        raise InstallUpgradeError("promoted candidate identity does not match")
    if not isinstance(prior_version, str) or not prior_version:
        raise InstallUpgradeError("prior version is missing from bootstrap state")
    return BootstrapResult("updated", root, prior_version, candidate_id)
