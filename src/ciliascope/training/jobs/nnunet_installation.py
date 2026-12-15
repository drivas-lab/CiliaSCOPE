"""Verify that the installed ``nnunetv2`` is the exact public 2.8.0 release by version
and source-tree SHA-256. CiliaSCOPE trainers copy three upstream methods and resolve
via ``nnUNet_extTrainer``. A local ``2.8.0+ciliascope.<tree>`` build is refused
because nnU-Net searches inside ``nnunetv2`` first and would shadow CiliaSCOPE's
classes.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ciliascope.code_identity import compute_source_tree_sha256
from ciliascope.hashing import sha256_of_file
from ciliascope.runtime.nnunet_subprocess import interpreter_console_script

TRAINING_COMMANDS = (
    "nnUNetv2_plan_and_preprocess",
    "nnUNetv2_extract_fingerprint",
    "nnUNetv2_preprocess",
    "nnUNetv2_train",
)
#: The one nnunetv2 release CiliaSCOPE's trainers are written against.
STOCK_NNUNET_VERSION = "2.8.0"
#: ``compute_source_tree_sha256`` of that release's ``nnunetv2`` package: the
#: 190 Python files of upstream tag v2.8.0 (commit
#: c65537bebc5b50356df5dad352474bc3389e5e8b), which are the Python files of the
#: PyPI wheel. An install whose files differ (a CiliaSCOPE build installed from
#: its source tree reports plain 2.8.0, for one) is refused.
STOCK_NNUNET_SOURCE_TREE_SHA256 = "7d8000ed2af285655d2b9c693c4a400b4b0b57584e44c2e9e0808d55617d90be"
# A CiliaSCOPE build's version 2.8.0+ciliascope.<tree> satisfies ==2.8.0, so a
# plain install keeps one that is already there; only a forced reinstall
# replaces it.
_REINSTALL_INSTRUCTION = (
    f"replace it with the public release: pip install --force-reinstall --no-deps "
    f"nnunetv2=={STOCK_NNUNET_VERSION}"
)


@dataclass(frozen=True)
class NnUnetInstallation:
    """Verified ``nnunetv2`` installation record: package root, ``source_tree_sha256``,
    ``package_version``, and ``TRAINING_COMMANDS`` mapped to ``(path, sha256)``.
    """

    source_root: Path
    source_tree_sha256: str
    package_version: str
    # Command name to (resolved path, SHA-256 of that file).
    executables: Mapping[str, tuple[str, str]]

    def executable(self, name: str) -> str:
        return self.executables[name][0]

    def executable_sha256(self, name: str) -> str:
        return self.executables[name][1]

    def to_dict(self) -> dict[str, object]:
        return {
            "source_root": str(self.source_root),
            "source_tree_sha256": self.source_tree_sha256,
            "package_version": self.package_version,
            "executables": {name: {"path": path, "sha256": digest}
                            for name, (path, digest) in sorted(self.executables.items())},
        }


@dataclass(frozen=True)
class ImportedNnUnet:
    """Imported ``nnunetv2`` package identity: resolved ``package_dir``,
    ``package_version``, and ``source_tree_sha256``.
    """

    package_dir: Path
    package_version: str
    source_tree_sha256: str


def imported_stock_nnunet() -> ImportedNnUnet:
    """Verify and return the imported ``nnunetv2`` package. Raises ``RuntimeError`` if
    missing, not ``STOCK_NNUNET_VERSION`` (2.8.0), or its source digest differs from
    ``STOCK_NNUNET_SOURCE_TREE_SHA256``.
    """

    try:
        import nnunetv2
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"nnunetv2 is not installed; CiliaSCOPE training needs nnunetv2=={STOCK_NNUNET_VERSION}"
        ) from error
    version = importlib.metadata.version("nnunetv2")
    require_stock_nnunet_version(version)
    package_dir = Path(nnunetv2.__file__).resolve().parent
    tree_sha256 = compute_source_tree_sha256(package_dir)
    if tree_sha256 != STOCK_NNUNET_SOURCE_TREE_SHA256:
        raise RuntimeError(
            f"the installed nnunetv2 {version} at {package_dir} is not the public release: its "
            f"source tree hashes to {tree_sha256}, the release's to {STOCK_NNUNET_SOURCE_TREE_SHA256}; "
            f"{_REINSTALL_INSTRUCTION}"
        )
    return ImportedNnUnet(
        package_dir=package_dir, package_version=version, source_tree_sha256=tree_sha256
    )


def installed_nnunet() -> NnUnetInstallation:
    """Verify stock ``nnunetv2`` 2.8.0 and locate each command in ``TRAINING_COMMANDS``
    beside this interpreter with its SHA-256. Raises ``RuntimeError`` if any check
    fails.
    """

    imported = imported_stock_nnunet()
    executables: dict[str, tuple[str, str]] = {}
    for name in TRAINING_COMMANDS:
        path = interpreter_console_script(name)
        if path is None:
            raise RuntimeError(f"{name} is not installed beside this Python interpreter")
        executables[name] = (str(path), sha256_of_file(path))
    return NnUnetInstallation(
        source_root=imported.package_dir.parent,
        source_tree_sha256=imported.source_tree_sha256,
        package_version=imported.package_version,
        executables=executables,
    )


def require_stock_nnunet_pins(*, package_version: str, source_tree_sha256: str) -> None:
    """Raise ``ValueError`` unless ``package_version`` and ``source_tree_sha256`` match
    stock ``nnunetv2`` 2.8.0.
    """

    if (
        package_version != STOCK_NNUNET_VERSION
        or source_tree_sha256 != STOCK_NNUNET_SOURCE_TREE_SHA256
    ):
        raise ValueError(
            f"the pin names nnunetv2 {package_version} with source digest {source_tree_sha256}, "
            f"but CiliaSCOPE trains only over the public nnunetv2 {STOCK_NNUNET_VERSION}, whose "
            f"source digest is {STOCK_NNUNET_SOURCE_TREE_SHA256}"
        )


def require_stock_nnunet_version(version: str) -> None:
    """Raise ``RuntimeError`` unless ``version`` equals ``STOCK_NNUNET_VERSION``,
    calling out ``+ciliascope`` builds explicitly.
    """

    if version == STOCK_NNUNET_VERSION:
        return
    if "+ciliascope" in version:
        raise RuntimeError(
            f"the installed nnunetv2 {version} is a CiliaSCOPE build of nnU-Net, whose own trainer "
            f"classes nnU-Net would find before CiliaSCOPE's; {_REINSTALL_INSTRUCTION}"
        )
    raise RuntimeError(
        f"the installed nnunetv2 is {version}, but CiliaSCOPE's trainers are written against "
        f"nnunetv2 {STOCK_NNUNET_VERSION} exactly; {_REINSTALL_INSTRUCTION}"
    )


__all__ = [
    "ImportedNnUnet",
    "NnUnetInstallation",
    "STOCK_NNUNET_SOURCE_TREE_SHA256",
    "STOCK_NNUNET_VERSION",
    "TRAINING_COMMANDS",
    "imported_stock_nnunet",
    "installed_nnunet",
    "require_stock_nnunet_pins",
    "require_stock_nnunet_version",
]
