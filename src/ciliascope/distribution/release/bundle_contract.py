"""Structural validation for a staged ciliascope bundle."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ciliascope.distribution.release.artifact_manifest import ARTIFACT_ROLE_DISTRIBUTIONS
from ciliascope.distribution.release.model_pack_folders import model_pack_directories
from ciliascope.distribution.release.wheel_identity import read_wheel_identity
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.training.jobs.nnunet_installation import STOCK_NNUNET_VERSION

_TASKS = {"start", "update-app"}
_ENVIRONMENTS = {"ciliascope", "train", "cuda"}
_FEATURES = {"cpu", "cuda", "runtime-torch", "runtime", "train"}
_BUNDLE_PLATFORMS = {"win-64", "osx-arm64"}
# CUDA torch has no osx-arm64 build, so the GPU environment locks Windows only.
_WINDOWS_ONLY_ENVIRONMENTS = {"cuda"}
_LOCK_ENVIRONMENTS = _ENVIRONMENTS | {"default"}
# The wheels a bundle carries, one of each: the ciliascope application. nnU-Net
# is not among them: the runtime environments install the public nnunetv2
# release from PyPI, like torch, and CiliaSCOPE's trainers ship inside the
# ciliascope wheel. Model weights are not among them either: they are pack
# folders under models/<role>/<folder>/.
_DISTRIBUTIONS = frozenset(ARTIFACT_ROLE_DISTRIBUTIONS.values())
# The distribution prefix the model wheels of earlier bundles carried. A bundle
# carrying or requiring one is refused by name.
_MODEL_WHEEL_PREFIX = "ciliascope-model-"
# CiliaSCOPE's trainers subclass one nnunetv2 release and copy three of its
# methods, so every nnunetv2 requirement in the bundle manifest names exactly
# that release; a range would let the environment resolve a release whose
# training code differs from the code the trainers were written against.
_NNUNET_DISTRIBUTION = "nnunetv2"
_NNUNET_REQUIREMENT = f"=={STOCK_NNUNET_VERSION}"


@dataclass(frozen=True)
class BundleContractReport:
    manifest_path: Path
    lock_path: Path
    wheel_paths: tuple[Path, ...]
    task_names: tuple[str, ...]
    model_pack_paths: tuple[Path, ...]


def _relative_wheel_path(value: str, *, label: str) -> PurePosixPath:
    normalized = value.strip()
    lowered = normalized.lower()
    if (
        not normalized
        or "\\" in normalized
        or lowered.startswith("file:")
        or re.match(r"^[a-zA-Z]:", normalized)
        or normalized.startswith("/")
    ):
        raise ValueError(f"{label} must be an archive-relative wheel path: {value!r}")
    path = PurePosixPath(normalized)
    if ".." in path.parts or "crates" in {part.lower() for part in path.parts}:
        raise ValueError(f"{label} escapes the bundle wheel directory: {value!r}")
    if path.as_posix().rstrip("/") not in {"wheels", "./wheels"} and not (
        len(path.parts) == 2 and path.parts[0] == "wheels"
    ):
        raise ValueError(f"{label} must resolve beneath ./wheels: {value!r}")
    return path


def _walk(value: Any, location: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}" if location else str(key)
            yield child_location, key, child
            yield from _walk(child, child_location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{location}[{index}]")


def _normalized_distribution(name: object) -> str:
    return str(name).lower().replace("_", "-")


def _model_wheel_refusal(distributions: list[str]) -> ValueError:
    return ValueError(
        f"bundle carries or requires model wheels {', '.join(sorted(distributions))}; "
        "model weights belong in models/<role>/<pack>/, not in a wheel"
    )


def _refuse_model_wheel_requirements(manifest: dict[str, Any]) -> None:
    """Refuse a manifest that requires a model wheel anywhere."""
    required = sorted(
        {
            _normalized_distribution(key)
            for _location, key, _child in _walk(manifest)
            if _normalized_distribution(key).startswith(_MODEL_WHEEL_PREFIX)
        }
    )
    if required:
        raise _model_wheel_refusal(required)


def _validate_nnunet_requirements(manifest: dict[str, Any]) -> None:
    """Refuse any nnunetv2 requirement other than the exact supported release.

    A table-valued requirement (a path, URL, git or custom-index source) is
    refused as well: nnunetv2 comes from PyPI.
    """
    for location, key, child in _walk(manifest):
        if _normalized_distribution(key) != _NNUNET_DISTRIBUTION:
            continue
        if child != _NNUNET_REQUIREMENT:
            raise ValueError(
                f"{location} must require nnunetv2 {_NNUNET_REQUIREMENT!r} from PyPI, "
                f"the release CiliaSCOPE's trainers are written against; got {child!r}"
            )


def _validate_manifest(manifest: dict[str, Any]) -> tuple[str, ...]:
    if set(manifest.get("environments", {})) != _ENVIRONMENTS:
        raise ValueError(
            f"runtime manifest must define exactly the {sorted(_ENVIRONMENTS)} environments"
        )
    if set(manifest.get("feature", {})) != _FEATURES:
        raise ValueError(
            f"runtime manifest must define exactly the {sorted(_FEATURES)} features"
        )
    tasks = set(manifest.get("tasks", {}))
    if tasks != _TASKS:
        raise ValueError(f"runtime task set must be exactly {sorted(_TASKS)}")

    for location, key, child in _walk(manifest):
        normalized_key = str(key).lower().replace("_", "-")
        if normalized_key == "editable" and child is True:
            raise ValueError(f"editable dependency is forbidden at {location}")
        if normalized_key == "path" and isinstance(child, str):
            _relative_wheel_path(child, label=location)
    _validate_nnunet_requirements(manifest)
    _refuse_model_wheel_requirements(manifest)
    return tuple(sorted(tasks))


# Python source distributions. Checked only on PyPI entries: a conda
# package's .tar.bz2 is the older format for a built package, not source.
_SOURCE_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.bz2", ".tgz", ".zip")


def _lock_wheel_paths(lock: Any, *, wheel_root: Path) -> set[str]:
    paths: set[str] = set()
    expected_wheel_index_suffix = f"/{wheel_root.name.lower()}"

    def record_archive_path(value: str, *, location: str) -> None:
        if value in {"./wheels/", "wheels/"}:
            _relative_wheel_path(value, label=location)
            return
        if value.endswith("/"):
            raise ValueError(f"lock wheel path must identify a file: {value!r}")
        wheel_path = _relative_wheel_path(value, label=location)
        if wheel_path.suffix.lower() != ".whl":
            raise ValueError(f"lock wheel path must identify a wheel archive: {value!r}")
        paths.add(wheel_path.name)

    def visit(value: Any, location: str = "lock", *, conda: bool = False) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "editable" and child is True:
                    raise ValueError(f"editable lock entry is forbidden at {location}")
                if key == "index" and "pypi" in value and isinstance(child, str):
                    normalized_index = child.replace("\\", "/").rstrip("/").lower()
                    # A local (file://) wheel index must be the bundle's own
                    # ./wheels directory. Remote indexes are expected: the
                    # deep-learning stack resolves from PyPI and the CUDA torch
                    # index at install time and is not bundled.
                    if normalized_index.startswith("file:") and not normalized_index.endswith(
                        expected_wheel_index_suffix
                    ):
                        raise ValueError(
                            f"lock wheel file index is outside the staged bundle: {child!r}"
                        )
                    continue
                visit(child, f"{location}.{key}", conda=conda or key == "conda")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{location}[{index}]", conda=conda)
        elif isinstance(value, str):
            normalized = value.replace("\\", "/")
            lowered = normalized.lower()
            if not conda and lowered.endswith(_SOURCE_ARCHIVE_SUFFIXES) and (
                lowered.startswith(("https://", "http://", "./", "wheels/"))
            ):
                # A source archive is compiled on the annotator's computer at
                # first launch, where no build toolchain can be assumed.
                raise ValueError(
                    f"lock installs a package from a source archive, which the "
                    f"annotator's computer would have to build: {value!r}"
                )
            if lowered.startswith("file:") or "../" in normalized or "/crates/" in lowered:
                raise ValueError(f"lock path is outside the bundle: {value!r}")
            if "./wheels/" in lowered and not normalized.startswith("./wheels/"):
                raise ValueError(f"lock path is outside the bundle: {value!r}")
            if normalized.startswith("./wheels/"):
                record_archive_path(normalized, location=location)
            elif normalized.startswith("wheels/"):
                record_archive_path(normalized, location=location)

    visit(lock)
    return paths


def _validate_lock_environments(lock: Any) -> None:
    if not isinstance(lock, dict):
        raise ValueError("lock must be a mapping")
    environments = lock.get("environments")
    if not isinstance(environments, dict) or set(environments) != _LOCK_ENVIRONMENTS:
        raise ValueError(
            "lock must contain the ciliascope, train, and cuda environments and "
            "Pixi's implicit default"
        )

    default = environments["default"]
    if not isinstance(default, dict) or set(default) != {"channels", "packages"}:
        raise ValueError("implicit default lock environment must contain only base conda data")
    default_packages = default.get("packages")
    if not isinstance(default_packages, dict) or set(default_packages) != _BUNDLE_PLATFORMS:
        raise ValueError(
            f"implicit default must lock both bundle platforms {sorted(_BUNDLE_PLATFORMS)}"
        )
    for records in default_packages.values():
        if not isinstance(records, list) or any(
            not isinstance(record, dict)
            or set(record) != {"conda"}
            or not isinstance(record["conda"], str)
            for record in records
        ):
            raise ValueError(
                "implicit default lock environment must contain only conda records"
            )

    # Each runtime environment resolves the bundled wheels; the GPU (cuda)
    # environment locks Windows only, the others lock both bundle platforms.
    for env_name in sorted(_ENVIRONMENTS):
        env = environments[env_name]
        if not isinstance(env, dict):
            raise ValueError(f"{env_name} lock environment must be a mapping")
        env_packages = env.get("packages")
        if not isinstance(env_packages, dict):
            raise ValueError(
                f"{env_name} lock environment must declare platform package selections"
            )
        expected_platforms = (
            {"win-64"} if env_name in _WINDOWS_ONLY_ENVIRONMENTS else _BUNDLE_PLATFORMS
        )
        if set(env_packages) != expected_platforms:
            raise ValueError(
                f"{env_name} lock environment platforms must be exactly "
                f"{sorted(expected_platforms)}"
            )
        if not any(
            isinstance(record, dict)
            and isinstance(record.get("pypi"), str)
            and record["pypi"].replace("\\", "/").startswith("./wheels/")
            for records in env_packages.values()
            for record in records
        ):
            raise ValueError(
                f"{env_name} lock environment must resolve the bundled ./wheels/"
            )


def _wheel_identity(path: Path) -> tuple[str, str, tuple[str, ...]]:
    """Normalized distribution name, version and tags of a bundled wheel."""
    identity = read_wheel_identity(path)
    distribution = _normalized_distribution(identity.distribution)
    if distribution.startswith(_MODEL_WHEEL_PREFIX):
        raise _model_wheel_refusal([distribution])
    if distribution not in _DISTRIBUTIONS:
        raise ValueError(f"wheel {path.name} has an unsupported identity")
    return distribution, identity.version, identity.tags


def _validate_roles(wheels: tuple[Path, ...]) -> None:
    roles = [
        _normalized_distribution(read_wheel_identity(wheel).distribution) for wheel in wheels
    ]
    expected = set(_DISTRIBUTIONS)
    observed = set(roles)
    model_wheels = [role for role in observed if role.startswith(_MODEL_WHEEL_PREFIX)]
    if model_wheels:
        raise _model_wheel_refusal(model_wheels)
    duplicates = sorted(role for role in observed if roles.count(role) > 1)
    if duplicates:
        raise ValueError(f"ambiguous bundle wheel roles: {duplicates}")
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        note = (
            "; nnunetv2 installs from PyPI and is not bundled"
            if _NNUNET_DISTRIBUTION in extra
            else ""
        )
        raise ValueError(
            f"bundle wheel roles differ from the required set; "
            f"missing={missing} extra={extra}{note}"
        )


def validate_staged_bundle_contract(root: Path) -> BundleContractReport:
    """Validate manifest, lock, wheel containment, pins, roles, and model packs."""

    root = Path(root).resolve()
    manifest_path = root / "pixi.toml"
    lock_path = root / "pixi.lock"
    if not manifest_path.is_file() or not lock_path.is_file():
        raise ValueError("bundle must contain pixi.toml and pixi.lock")
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"invalid runtime manifest path or syntax: {error}") from error
    task_names = _validate_manifest(manifest)
    lock = read_yaml_document(lock_path)
    _validate_lock_environments(lock)
    wheel_root = (root / "wheels").resolve()
    if not wheel_root.is_dir() or not wheel_root.is_relative_to(root):
        raise ValueError("bundle wheels directory is missing or outside the archive root")
    pinned = _lock_wheel_paths(lock, wheel_root=wheel_root)
    wheel_paths = tuple(sorted((root / "wheels").glob("*.whl")))
    for wheel in wheel_paths:
        resolved = wheel.resolve()
        if not resolved.is_relative_to(wheel_root) or resolved != wheel.absolute():
            raise ValueError(f"wheel symlink escapes the bundle: {wheel.name}")
    present = {path.name for path in wheel_paths}
    if present != pinned:
        raise ValueError(
            f"lock wheel pins differ from archive wheels; missing={sorted(present - pinned)} "
            f"extra={sorted(pinned - present)}"
        )
    _validate_roles(wheel_paths)
    model_pack_paths = model_pack_directories(root)
    return BundleContractReport(
        manifest_path=manifest_path,
        lock_path=lock_path,
        wheel_paths=wheel_paths,
        task_names=task_names,
        model_pack_paths=model_pack_paths,
    )


_PINNED_DISTRIBUTIONS = ("ciliascope",)


def wheel_versions(wheel_root: Path) -> dict[str, str]:
    """Map each wheel's normalized distribution name to its version."""
    versions: dict[str, str] = {}
    for wheel in sorted(wheel_root.glob("*.whl")):
        name, version, _tags = _wheel_identity(wheel)
        versions[name] = version
    return versions


def pin_bundle_manifest_versions(text: str, versions: dict[str, str]) -> str:
    """Pin the bundle manifest's workspace version and application dependency.

    Rewrites ``version = "..."`` in the workspace table and the
    ``ciliascope = "<spec>"`` PyPI dependency line to the exact version of the
    application wheel being bundled; extra entries in ``versions`` are ignored.
    A manifest that requires a model wheel is refused, because a bundle carries
    its model weights as pack folders. Only string-valued lines are dependency specs;
    the ``[environments]`` table also opens a line with ``ciliascope = `` but its
    value is an inline table, which is left untouched. nnunetv2 is not a
    bundled wheel and is not rewritten: the manifest must already require
    exactly the supported PyPI release in its runtime feature, and nowhere
    require anything else. The result must still parse as TOML with the
    environments intact, or a ValueError is raised.
    """
    missing = [name for name in _PINNED_DISTRIBUTIONS if name not in versions]
    if missing:
        raise ValueError(f"required wheel distribution is missing: {', '.join(missing)}")
    lines = []
    for line in text.splitlines():
        if line.startswith('version = "'):
            line = f'version = "{versions["ciliascope"]}"'
        else:
            for distribution in _PINNED_DISTRIBUTIONS:
                if line.startswith(f'{distribution} = "'):
                    line = f'{distribution} = "=={versions[distribution]}"'
                    break
        lines.append(line)
    pinned = "\n".join(lines) + "\n"
    manifest = tomllib.loads(pinned)
    if set(manifest.get("environments", {})) != _ENVIRONMENTS:
        raise ValueError("pinning the bundle manifest disturbed the environments table")
    _validate_nnunet_requirements(manifest)
    _refuse_model_wheel_requirements(manifest)
    runtime = manifest.get("feature", {}).get("runtime", {}).get("pypi-dependencies", {})
    if _NNUNET_DISTRIBUTION not in runtime:
        raise ValueError(
            f"bundle manifest runtime feature must require nnunetv2 {_NNUNET_REQUIREMENT!r}"
        )
    return pinned


def render_platform_marker(*, version: str, platform: str) -> str:
    """Render the ``PLATFORM.txt`` a cut bundle carries at its root.

    The release script writes this text verbatim, and the updater reads the
    ``Release:`` and ``Platform:`` lines back to decide whether a downloaded
    candidate may replace the install it runs from. Rendering it here keeps
    the writer and the reader on one format, so a test can build an install
    exactly the way a cut does.
    """
    return (
        f"Annotator release v{version}\n"
        f"Release: {version}\n"
        f"Platform: {platform}\n"
        "\n"
        "This bundle carries the CiliaSCOPE application wheel, the same\n"
        "pure-Python files in every platform's bundle, the pixi configuration\n"
        "and lockfile that pin the rest of the dependency stack, the nucleus\n"
        "and cilium model packs under models/, and\n"
        "the ANNOTATING.md walkthrough. See ANNOTATING.md to set up and launch.\n"
    )


__all__ = [
    "BundleContractReport",
    "pin_bundle_manifest_versions",
    "render_platform_marker",
    "validate_staged_bundle_contract",
    "wheel_versions",
]
