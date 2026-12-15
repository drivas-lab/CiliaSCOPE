"""Content digests that identify the code a run executed.

A trained model or scored result is reproducible only if the exact code that
produced it can be named. This module computes those names from bytes rather
than from version strings: ``fingerprint_code_components`` and
``resolve_runtime_code_fingerprint`` hash the source of the loaded CiliaSCOPE
packages, and ``compute_source_tree_sha256`` hashes a Python source tree (the
installed nnU-Net package, for one) with line endings normalized so the same
commit gives the same digest on every platform.

CiliaSCOPE is pure Python, so its source bytes identify it completely. Runs
recorded while it still carried a compiled topology extension hold fingerprints
that also covered that extension's embedded workspace digest; those records
stay the identity of those runs and are never recomputed. A fingerprint taken
now covers no compiled component, so it cannot coincide with one of them.

The module stays light at import time because the nnU-Net prediction worker,
a child process in the nnU-Net environment, imports it to check its source
tree before running.
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path

from ciliascope.contracts.code_provenance import CodeProvenance
from ciliascope.hashing import sha256_of_file, text_lf_bytes
from ciliascope.runtime.provenance import package_version, source_revision

_REQUIRED_RUNTIME_COMPONENTS = (
    "ciliascope",
    "ciliascope_napari",
)
_GENERATED_SUFFIXES = frozenset({".pyc", ".pyo"})
_PLATFORM_BINARY_SUFFIXES = frozenset({".dll", ".dylib", ".pyd", ".so"})
_TEXT_CODE_SUFFIXES = frozenset(
    {".cfg", ".ini", ".md", ".py", ".pyi", ".toml", ".txt", ".yaml", ".yml"}
)


def fingerprint_code_components(components: Mapping[str, str | Path]) -> str:
    """Hash the source bytes of named code components.

    A component is a package directory or a single source file. A compiled
    library cannot be identified by its bytes across platforms, so a component
    that is one is refused.
    """

    if not components:
        raise ValueError("at least one code component is required")
    digest = hashlib.sha256()
    file_count = 0
    for component_name, component_path in sorted(components.items()):
        root = Path(component_path)
        if root.is_file():
            if root.suffix.lower() in _PLATFORM_BINARY_SUFFIXES:
                raise ValueError(
                    f"code component {component_name!r} is a compiled library, "
                    "which its bytes do not identify across platforms"
                )
            files = [(root.name, root)]
        elif root.is_dir():
            files = [
                (path.relative_to(root).as_posix(), path)
                for path in root.rglob("*")
                if _is_runtime_code_file(
                    path,
                    root=root,
                    component_name=component_name,
                )
            ]
        else:
            raise ValueError(
                f"code component {component_name!r} does not exist: {root}"
            )
        if not files:
            raise ValueError(f"code component {component_name!r} contains no files")
        digest.update(f"component\0{component_name}\n".encode())
        for logical_path, path in sorted(files):
            content = _canonical_code_bytes(path)
            digest.update(f"file\0{logical_path}\0{len(content)}\0".encode())
            digest.update(content)
            digest.update(b"\n")
            file_count += 1
    if file_count == 0:
        raise ValueError("no runtime code files were found")
    return digest.hexdigest()


def _canonical_code_bytes(path: Path) -> bytes:
    content = path.read_bytes()
    if path.suffix.lower() in _TEXT_CODE_SUFFIXES:
        return content.replace(b"\r\n", b"\n")
    return content


def compute_source_tree_sha256(
    root: Path, *, exclude_relative: frozenset[str] = frozenset()
) -> str:
    """Hash every Python source file under ``root`` with LF normalization.

    ``exclude_relative`` names relative POSIX paths to skip, so a build-time
    generated file (for example a version stamp) can be left out to keep the
    digest identical between a source checkout and an installed wheel of the
    same commit.
    """

    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"source-tree root is not a directory: {root}")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if relative in exclude_relative:
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text_lf_bytes(path))
        digest.update(b"\0")
    return digest.hexdigest()


def resolve_runtime_code_fingerprint() -> str:
    """Fingerprint the source of the loaded CiliaSCOPE packages."""

    components: dict[str, Path] = {}
    for component_name in _REQUIRED_RUNTIME_COMPONENTS:
        components[component_name] = _component_path(component_name)
    return fingerprint_code_components(components)


def resolve_live_code_provenance(
    *,
    source_bundle_path: str | Path | None = None,
) -> CodeProvenance:
    """Describe the code content loaded by the current process."""

    return CodeProvenance(
        code_fingerprint=resolve_runtime_code_fingerprint(),
        package_version=package_version(),
        training_commit_sha=source_revision(),
        source_bundle_sha256=(
            None
            if source_bundle_path is None
            else sha256_of_file(Path(source_bundle_path))
        ),
    )


def _component_path(component_name: str) -> Path:
    spec = importlib.util.find_spec(component_name)
    if spec is None:
        raise ValueError(
            f"required runtime code component is unavailable: {component_name}"
        )
    locations = list(spec.submodule_search_locations or ())
    if locations:
        if len(locations) != 1:
            raise ValueError(
                f"runtime code component has ambiguous locations: {component_name}"
            )
        return Path(locations[0])
    if spec.origin is None:
        raise ValueError(f"runtime code component has no file: {component_name}")
    return Path(spec.origin)


def _is_runtime_code_file(
    path: Path,
    *,
    root: Path,
    component_name: str,
) -> bool:
    if not path.is_file():
        return False
    relative = path.relative_to(root)
    if "__pycache__" in relative.parts:
        return False
    if component_name == "ciliascope" and relative.as_posix() == "_version.py":
        return False
    # A compiled library inside a package would run code its source bytes do
    # not name, so the fingerprint refuses it rather than leave it unhashed.
    if path.suffix.lower() in _PLATFORM_BINARY_SUFFIXES:
        raise ValueError(
            f"code component {component_name!r} contains a compiled library, "
            f"which its bytes do not identify across platforms: {relative.as_posix()}"
        )
    return path.suffix.lower() not in _GENERATED_SUFFIXES
