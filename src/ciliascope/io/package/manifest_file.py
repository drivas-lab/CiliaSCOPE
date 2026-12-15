"""A sample package's manifest, read for what one part of it says.

The package reader (:func:`~ciliascope.io.package.reader.load_sample_package`)
opens a package whole. Many readers need one part of a package without
opening it: its channels, its pixel size, its mask digests, its source
fingerprint, whether it holds a finalization record. Each of them reads the
manifest here, so the refusal the package reader makes of a package CiliaML
wrote (see :mod:`ciliascope.io.workspace.ciliaml_workspace`) is made for
every such read too, before the manifest is parsed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ciliascope.contracts.sample_package_errors import (
    CILIAML_PACKAGE_REFUSAL,
    SamplePackageSemanticError,
)
from ciliascope.io.workspace.ciliaml_workspace import package_carries_ciliaml_identity
from ciliascope.io.yaml_files import read_yaml

MANIFEST_FILENAME = "sample.yaml"


def package_manifest_path(package_dir_or_manifest: str | Path) -> Path:
    """The ``sample.yaml`` of the package at ``package_dir_or_manifest`` (a folder or the file)."""

    path = Path(package_dir_or_manifest)
    return path if path.name.endswith(".yaml") else path / MANIFEST_FILENAME


def refuse_package_ciliaml_wrote(package_dir: str | Path) -> None:
    """Raise the package reader's refusal when the package at ``package_dir`` is one CiliaML wrote.

    Such a package carries CiliaML's name in its manifest or in the root
    metadata of its array store
    (:func:`~ciliascope.io.workspace.ciliaml_workspace.package_carries_ciliaml_identity`).

    Parameters
    ----------
    package_dir : str | Path
        The package directory.

    Raises
    ------
    SamplePackageSemanticError
        A ``ValueError`` with the reader's sentence, if the package is one
        CiliaML wrote, so a caller that treats a package it cannot read as
        one that declares nothing does the same here.
    """

    if package_carries_ciliaml_identity(package_dir):
        raise SamplePackageSemanticError(
            package_path=Path(package_dir), message=CILIAML_PACKAGE_REFUSAL
        )


def read_package_manifest(package_dir_or_manifest: str | Path) -> Any:
    """What a package's ``sample.yaml`` holds, parsed, for a read of one part of the package.

    Parameters
    ----------
    package_dir_or_manifest : str | Path
        The package directory, or its ``.yaml`` manifest.

    Returns
    -------
    Any
        The parsed YAML document.

    Raises
    ------
    SamplePackageSemanticError
        If the package is one CiliaML wrote
        (:func:`refuse_package_ciliaml_wrote`); checked first.
    Exception
        Otherwise, whatever :func:`~ciliascope.io.yaml_files.read_yaml`
        raises for the file.
    """

    manifest_path = package_manifest_path(package_dir_or_manifest)
    refuse_package_ciliaml_wrote(manifest_path.parent)
    return read_yaml(manifest_path)


def read_package_manifest_mapping_or_none(
    package_dir_or_manifest: str | Path,
) -> dict[str, Any] | None:
    """The mapping a package's ``sample.yaml`` holds, or ``None`` when it gives none.

    For a reader that treats a package it cannot read as one that records
    nothing.

    Parameters
    ----------
    package_dir_or_manifest : str | Path
        The package directory, or its ``.yaml`` manifest.

    Returns
    -------
    dict[str, Any] | None
        The manifest mapping, or ``None`` when the file is absent, cannot
        be read or parsed, does not hold a mapping, or belongs to a package
        CiliaML wrote (:func:`read_package_manifest`).
    """

    manifest_path = package_manifest_path(package_dir_or_manifest)
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_package_manifest(manifest_path)
    except Exception:
        return None
    return manifest if isinstance(manifest, dict) else None


__all__ = [
    "MANIFEST_FILENAME",
    "package_manifest_path",
    "read_package_manifest",
    "read_package_manifest_mapping_or_none",
    "refuse_package_ciliaml_wrote",
]
