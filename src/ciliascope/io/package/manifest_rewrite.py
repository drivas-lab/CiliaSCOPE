"""Rewrite the manifest of a sample package where the package lies."""

from __future__ import annotations

from pathlib import Path

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_package

_MANIFEST_NAME = "sample.yaml"


def rewrite_package_manifest(package: SamplePackage, package_dir: str | Path) -> None:
    """Overwrite ``package_dir/sample.yaml`` from ``package`` in place, raising
    :exc:`CiliaMLWriteRefused` without writing if ``package_dir`` was written by
    CiliaML. In-place manifest edits go through this helper. Centerline and
    finalization writers enforce the same refusal directly before modifying the
    package.
    """
    package_dir = Path(package_dir)
    refuse_writing_into_ciliaml_package(package_dir)
    package.write_yaml(package_dir / _MANIFEST_NAME)


__all__ = ["rewrite_package_manifest"]
