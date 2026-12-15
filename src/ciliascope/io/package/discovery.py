"""Shared discovery for sample-package directories."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Literal

PackageLayout = Literal["nested", "direct", "direct_or_nested"]

SAMPLE_MANIFEST_NAME = "sample.yaml"

# How many folders below the packages root a package directory sits in each
# layout: ``<sample_id>/`` directly, ``<slide_id>/<sample_id>/`` nested.
_PACKAGE_DEPTHS: dict[str, tuple[int, ...]] = {
    "direct": (1,),
    "nested": (2,),
    "direct_or_nested": (1, 2),
}


def is_package_dir_position(parts: tuple[str, ...], *, layout: PackageLayout) -> bool:
    """Whether a folder ``parts`` below a packages root is where ``layout`` places a package.

    The folder sits at the layout's depth and no folder on the way, itself
    included, is hidden (its name starting with a dot). This is the rule
    :func:`find_package_dirs` applies to a folder tree and
    :func:`package_dirs_in_archive_members` to the member names of a ZIP.
    """

    return len(parts) in _PACKAGE_DEPTHS[layout] and not any(part.startswith(".") for part in parts)


def find_package_dirs(
    packages_root: str | Path,
    *,
    sample_id: str | None = None,
    layout: PackageLayout = "nested",
    sort: bool = True,
) -> tuple[Path, ...]:
    """Return package directories under ``packages_root`` with ``sample.yaml``.

    Parameters
    ----------
    packages_root : str | Path
        The packages root.
    sample_id : str | None
        When given, only directories named ``sample_id`` are considered.
    layout : PackageLayout
        ``"nested"`` is the canonical workspace shape:
        ``packages/<slide_id>/<sample_id>/sample.yaml``. ``"direct"``
        covers transport folders that already point at package directories
        under their root, and ``"direct_or_nested"`` supports callers that
        accept either shape. Hidden folders are skipped.
    sort : bool
        Sort the result; otherwise direct candidates come first, in
        directory-listing order.

    Returns
    -------
    tuple[Path, ...]
        Directories at the layout's depth that hold ``sample.yaml``.
    """

    root = Path(packages_root)
    candidates: list[Path] = []
    if layout in {"direct", "direct_or_nested"}:
        candidates.extend(_direct_candidates(root, sample_id=sample_id))
    if layout in {"nested", "direct_or_nested"}:
        candidates.extend(_nested_candidates(root, sample_id=sample_id))

    package_dirs = tuple(
        candidate
        for candidate in candidates
        if candidate.is_dir() and (candidate / SAMPLE_MANIFEST_NAME).exists()
    )
    if not sort:
        return package_dirs
    return tuple(sorted(package_dirs))


def package_dirs_in_archive_members(
    member_names: Iterable[str], *, layout: PackageLayout
) -> tuple[PurePosixPath, ...]:
    """The package folders :func:`find_package_dirs` would find once these ZIP members are unpacked.

    A package folder is one holding a ``sample.yaml`` file at a position
    :func:`is_package_dir_position` accepts for ``layout``. Read from the
    names alone, so a ZIP can be surveyed without unpacking it.

    Parameters
    ----------
    member_names : Iterable[str]
        A ZIP's ``/``-separated member paths.
    layout : PackageLayout
        The package layout, as for :func:`find_package_dirs`.

    Returns
    -------
    tuple[PurePosixPath, ...]
        The package folders, sorted.
    """

    found = set()
    for name in member_names:
        if name.endswith("/"):
            continue
        path = PurePosixPath(name)
        if path.name == SAMPLE_MANIFEST_NAME and is_package_dir_position(path.parent.parts, layout=layout):
            found.add(path.parent)
    return tuple(sorted(found))


def walk_package_dirs(root: str | Path) -> tuple[Path, ...]:
    """Return every package directory at any depth under ``root``, sorted.

    For folders whose layout the caller does not control: an extracted archive,
    a delivery, a folder a scientist filed by hand. ``root`` itself counts when
    it holds a ``sample.yaml``. Hidden directories below ``root`` are not
    entered: batch runs and the cohort store keep in-flight, snapshot and
    superseded copies of a package there (``.package.incoming``,
    ``.measure.package.snapshot``, ``.package.superseded``), and a copy of a
    package is not a second package. Symlinked directories are not followed.

    Parameters
    ----------
    root : str | Path
        The folder to search. A missing ``root`` holds no packages.

    Returns
    -------
    tuple[Path, ...]
        Every directory holding a ``sample.yaml``, sorted.

    Raises
    ------
    OSError
        If a directory inside ``root`` cannot be listed; it is not skipped,
        because a subtree that went unread would otherwise look like a
        subtree with no packages.
    """

    root = Path(root)
    if not root.is_dir():
        return ()
    package_dirs: list[Path] = []
    for directory, subdirectories, file_names in root.walk(on_error=_raise):
        subdirectories[:] = [name for name in subdirectories if not name.startswith(".")]
        if SAMPLE_MANIFEST_NAME in file_names:
            package_dirs.append(directory)
    return tuple(sorted(package_dirs))


def _raise(error: OSError) -> None:
    raise error


def enumerate_package_candidates(packages_root: str | Path) -> tuple[Path, ...]:
    """Return every visible directory in the canonical two-level package tree.

    Unlike :func:`find_package_dirs`, a directory need not hold a
    ``sample.yaml`` to be listed.

    Parameters
    ----------
    packages_root : str | Path
        The packages root; a missing root yields nothing.

    Returns
    -------
    tuple[Path, ...]
        Every non-hidden ``<bucket>/<sample>`` directory, sorted.
    """

    root = Path(packages_root)
    if not root.is_dir():
        return ()
    return tuple(
        sorted(
            sample_dir
            for bucket_dir in root.iterdir()
            if bucket_dir.is_dir() and not bucket_dir.name.startswith(".")
            for sample_dir in bucket_dir.iterdir()
            if sample_dir.is_dir() and not sample_dir.name.startswith(".")
        )
    )


def _direct_candidates(root: Path, *, sample_id: str | None) -> Iterable[Path]:
    if sample_id is not None:
        return (root / sample_id,)
    if not root.is_dir():
        return ()
    return (
        child
        for child in root.iterdir()
        if child.is_dir() and is_package_dir_position((child.name,), layout="direct")
    )


def _nested_candidates(root: Path, *, sample_id: str | None) -> Iterable[Path]:
    if not root.is_dir():
        return ()
    slide_dirs = (
        child
        for child in root.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    )
    if sample_id is not None:
        return (slide_dir / sample_id for slide_dir in slide_dirs)
    return (
        sample_dir
        for slide_dir in slide_dirs
        for sample_dir in slide_dir.iterdir()
        if sample_dir.is_dir() and is_package_dir_position((slide_dir.name, sample_dir.name), layout="nested")
    )
