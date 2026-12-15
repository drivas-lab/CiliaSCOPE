"""Serialization and fingerprint helpers for orchestration contracts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Self, cast

from ciliascope.io.yaml_files import read_yaml, write_yaml


def require_schema(
    payload: Mapping[str, Any],
    expected: str,
    *,
    source: str | Path,
    key: str = "schema",
) -> None:
    """Require an exact schema value; raise ``ValueError`` naming both values otherwise."""
    observed = payload.get(key)
    if observed != expected:
        raise ValueError(f"{source}: {key} mismatch: expected {expected!r}, found {observed!r}")


def _freeze_yaml_value(value: object, field_name: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must not contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field_name} keys must be strings")
            frozen[key] = _freeze_yaml_value(item, f"{field_name}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_yaml_value(item, f"{field_name}[{index}]") for index, item in enumerate(value)
        )
    raise TypeError(f"{field_name} must contain only YAML-safe values, got {type(value).__name__}")


def freeze_yaml_mapping(value: object, field_name: str) -> Mapping[str, object]:
    """Return a read-only deep copy of a YAML mapping for a frozen contract field.

    Mappings become ``MappingProxyType`` and lists become tuples, so a snapshot
    held by a frozen dataclass cannot be mutated after its fingerprint is
    taken. Refuses non-string keys, non-finite floats, and any value YAML
    cannot represent.
    """

    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return cast(Mapping[str, object], _freeze_yaml_value(value, field_name))


def _thaw_yaml_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_yaml_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_yaml_value(item) for item in value]
    return value


def thaw_yaml_mapping(value: Mapping[str, object]) -> dict[str, object]:
    """Invert :func:`freeze_yaml_mapping` into plain dicts and lists for YAML output."""

    return cast(dict[str, object], _thaw_yaml_value(value))


def fingerprint_payload(payload: dict[str, Any]) -> str:
    """Return the SHA-256 hex digest of a payload's canonical encoding.

    Dataclasses are replaced by their ``to_dict()`` and paths by their text
    before encoding, and mapping keys are sorted, so the digest does not
    depend on insertion order.
    """
    canonical = _canonical_bytes(_normalize(payload))
    return hashlib.sha256(canonical).hexdigest()


def stringify_path(path: Path | str | None) -> str | None:
    """A path as text, with forward slashes for a ``Path``; ``None`` stays ``None``."""
    if path is None:
        return None
    if isinstance(path, Path):
        return path.as_posix()
    return str(path)


def parse_path(path: str | None) -> Path | None:
    """Manifest text as a ``Path``; ``None`` stays ``None``."""
    if path is None:
        return None
    return Path(path)


def serialize_path(path: Path | None, relative_to: Path | None = None) -> str | None:
    """A path as manifest text, relative to ``relative_to`` when it lies under it."""
    if path is None:
        return None
    if relative_to is not None:
        try:
            # Forward slashes, so the manifest resolves on every platform: a
            # path written with str() on Windows carries backslashes that a
            # POSIX reader cannot resolve.
            return path.relative_to(relative_to).as_posix()
        except ValueError:
            pass
    return stringify_path(path)


def resolve_path(path: str | None, root_dir: str | Path | None = None) -> Path | None:
    """A manifest path, joined to ``root_dir`` when it is relative and a root is given."""
    parsed = parse_path(path)
    if parsed is None or parsed.is_absolute() or root_dir is None:
        return parsed
    return Path(root_dir) / parsed


def _normalize(value: Any) -> Any:
    if is_dataclass(value):
        if hasattr(value, "to_dict"):
            return _normalize(value.to_dict())
        raise TypeError(f"dataclass {type(value).__name__} must define to_dict()")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _normalize(sub_value) for key, sub_value in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def _canonical_bytes(value: Any) -> bytes:
    """Encode a normalized value tree as type-tagged, length-prefixed, key-sorted bytes.

    The input :func:`fingerprint_payload` hashes. The bytes never leave the
    process; the encoding only has to be stable across runs, Python versions
    and third-party library upgrades.
    """

    if value is None:
        return b"N;"
    if value is True:
        return b"T;"
    if value is False:
        return b"F;"
    if isinstance(value, int):
        return b"i" + repr(value).encode("ascii") + b";"
    if isinstance(value, float):
        return b"f" + repr(value).encode("ascii") + b";"
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"s" + str(len(data)).encode("ascii") + b":" + data
    if isinstance(value, list):
        parts = b"".join(_canonical_bytes(item) for item in value)
        return b"l" + str(len(value)).encode("ascii") + b":" + parts
    if isinstance(value, dict):
        keys = list(value.keys())
        for key in keys:
            if not isinstance(key, str):
                raise TypeError(
                    f"fingerprint_payload requires string keys, got {type(key).__name__}"
                )
        keys.sort()
        parts: list[bytes] = []
        for key in keys:
            key_data = key.encode("utf-8")
            parts.append(b"k" + str(len(key_data)).encode("ascii") + b":" + key_data)
            parts.append(_canonical_bytes(value[key]))
        return b"d" + str(len(keys)).encode("ascii") + b":" + b"".join(parts)
    raise TypeError(f"fingerprint_payload cannot encode value of type {type(value).__name__}")


class ContractMixin:
    """Fingerprint and YAML round trip for a contract dataclass.

    The subclass supplies ``to_dict`` and a ``from_dict`` classmethod; the
    mixin derives ``fingerprint``, ``write_yaml`` and ``read_yaml`` from them,
    and refuses at class definition a subclass that lacks either, so no
    contract carries a ``read_yaml`` that cannot work.

    A contract whose YAML records paths relative to the file it is written to
    sets ``PATHS_RELATIVE_TO_FILE``. Its ``to_dict`` then takes
    ``relative_to`` and its ``from_dict`` takes ``root_dir``: ``write_yaml``
    passes the destination's directory as ``relative_to``, and ``read_yaml``
    passes the source's directory, spelled as the caller spelled it, as
    ``root_dir``. A recipe opened through a relative path therefore keeps
    relative paths in memory, and its fingerprint names no machine-specific
    location.

    A contract whose stored paths must reopen the same files after the
    working directory changes (a job spec launched from another directory, a
    prediction output replayed later) also sets
    ``PATHS_FROM_ABSOLUTE_DIRECTORY``; ``read_yaml`` then passes the source's
    absolute directory. ``absolute`` rather than ``resolve`` leaves symlinks
    and junctions in the path as the caller named them. ``fingerprint``
    hashes ``to_dict()`` with no ``relative_to``, so it sees the paths as
    held in memory.
    """

    PATHS_RELATIVE_TO_FILE: ClassVar[bool] = False
    PATHS_FROM_ABSOLUTE_DIRECTORY: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        missing = [name for name in ("to_dict", "from_dict") if not hasattr(cls, name)]
        if missing:
            raise TypeError(
                f"{cls.__name__} uses ContractMixin but defines no {' or '.join(missing)}; "
                "a contract without a YAML round trip takes its fingerprint from "
                "fingerprint_payload directly"
            )

    def fingerprint(self) -> str:
        return fingerprint_payload(self.to_dict())

    def write_yaml(self, path: str | Path) -> None:
        destination = Path(path)
        if self.PATHS_RELATIVE_TO_FILE:
            payload = self.to_dict(relative_to=destination.parent)
        else:
            payload = self.to_dict()
        write_yaml(destination, payload)

    @classmethod
    def read_yaml(cls, path: str | Path) -> Self:
        source = Path(path)
        payload = read_yaml(source)
        if cls.PATHS_RELATIVE_TO_FILE:
            directory = source.parent
            if cls.PATHS_FROM_ABSOLUTE_DIRECTORY:
                directory = source.absolute().parent
            return cls.from_dict(payload, root_dir=directory)
        return cls.from_dict(payload)
