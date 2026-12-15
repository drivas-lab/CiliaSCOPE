"""Cohort-table rows built from sample-package directories on disk.

Each package's manifest is read through the package reader and turned into
the row the corpus selection table shows, stamped with the manifest's
modification time. Reading and writing packages themselves lives in
``io.package.reader`` and ``io.package.writer``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.cohort_state import (
    CohortSampleRow,
    row_from_sample_package,
)
from ciliascope.io.package.image_key import package_image_key
from ciliascope.io.package.reader import load_sample_package


def rows_from_sample_package_dirs(
    package_dirs: Iterable[str | Path],
    *,
    read_package: Callable[[Path], SamplePackage | None] | None = None,
) -> tuple[CohortSampleRow, ...]:
    """Read each package off disk and build its cohort-table row.

    Parameters
    ----------
    package_dirs : Iterable[str | Path]
        Package directories. A directory given twice yields one row.
    read_package : Callable[[Path], SamplePackage | None] | None
        When given, may return a package already read from the directory
        (or ``None``); the manifest is read here only for the packages it
        does not supply.

    Returns
    -------
    tuple[CohortSampleRow, ...]
        One row per package, sorted by case-folded sample id then image
        key. Each row carries the key of its package's image
        (:func:`~ciliascope.io.package.image_key.package_image_key`, which
        reads an image only when its package is new or has changed since it
        was last read) and the manifest's modification time in UTC.

    Raises
    ------
    ValueError
        If two different package directories hold one image.
    """

    rows: list[CohortSampleRow] = []
    paths_by_image: dict[str, Path] = {}
    for package_dir_raw in package_dirs:
        package_dir = Path(package_dir_raw)
        manifest_path = package_dir / "sample.yaml"
        known = read_package(package_dir) if read_package is not None else None
        package = known if known is not None else load_sample_package(manifest_path)
        image_key = package_image_key(package_dir)
        prior = paths_by_image.get(image_key)
        if prior is not None:
            if prior.resolve() == package_dir.resolve():
                continue
            raise ValueError(
                f"sample packages {prior} and {package_dir} hold the same image; "
                "the corpus holds each image once"
            )
        paths_by_image[image_key] = package_dir
        mtime = manifest_path.stat().st_mtime
        rows.append(
            row_from_sample_package(
                package,
                package_dir=package_dir,
                image_key=image_key,
                last_modified=_format_mtime(mtime),
            )
        )
    return tuple(sorted(rows, key=lambda row: (row.sample_id.casefold(), row.image_key)))


def _format_mtime(timestamp: float) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
