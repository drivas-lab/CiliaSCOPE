"""Reading and writing YAML files.

Every YAML document the package reads is parsed here, by one loader with
three properties:

- It is the safe loader: plain scalars, lists and mappings, never an
  arbitrary Python object named by a tag.
- A mapping that repeats a key is refused. PyYAML's own loaders keep the last
  value silently, so a hand-edited record with a key pasted twice would be
  read as whichever copy came second. Merge keys (``<<: *defaults``) still
  work, and a mapping's own key may override one it merged in.
- Text is decoded as UTF-8 whatever the system locale. ``Path.read_text()``
  without an encoding uses the locale, which on a Korean-locale Windows is
  cp949 and fails on any YAML holding a micro sign or an em dash; every YAML
  file this project writes is UTF-8.

A parse error or a repeated key names the file, line and column, because the
document is parsed as a stream carrying the file's name. The errors keep
their PyYAML types: a malformed document, including one that uses a list or
a mapping as a key, raises :class:`yaml.YAMLError`, and a repeated key raises
:class:`DuplicateYamlKeyError`, which is both a ``YAMLError`` and a
``ValueError``, so a caller that already treats either as "malformed" still
does.

nnU-Net's ``dataset.json`` and ``plans.json`` are read here too: YAML is a
superset of JSON for those flat documents, so no JSON parser is needed.
"""

from __future__ import annotations

import collections.abc
import io
from pathlib import Path
from typing import Any

import yaml

from ciliascope.io.atomic import atomic_write_text

# The C parser when this PyYAML carries libyaml, the pure-Python one when it
# does not. Both share the same resolver and safe constructor, so a scalar is
# typed the same way either way; only the parse speed differs, and a run
# manifest listing forty images is half a megabyte of YAML read on every
# comparison.
_SafeLoaderBase = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class DuplicateYamlKeyError(yaml.constructor.ConstructorError, ValueError):
    """A YAML mapping names the same key twice."""


class _UniqueKeyLoader(_SafeLoaderBase):
    pass


_MERGE_TAG = "tag:yaml.org,2002:merge"


def _construct_mapping_without_duplicate_keys(
    loader: yaml.constructor.SafeConstructor,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    # Merge keys (``<<: *defaults``) are expanded first, exactly as the safe
    # loader does. Expansion puts the merged pairs ahead of the mapping's own
    # pairs, and a mapping's own key is allowed to override a merged one, so
    # only the mapping's own pairs, the tail of the expanded list, are checked
    # against each other.
    own_pair_count = sum(1 for key_node, _ in node.value if key_node.tag != _MERGE_TAG)
    loader.flatten_mapping(node)
    seen: set[Any] = set()
    for key_node, _ in node.value[len(node.value) - own_pair_count :]:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, collections.abc.Hashable):
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found unhashable key",
                key_node.start_mark,
            )
        if key in seen:
            raise DuplicateYamlKeyError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate YAML key: {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return yaml.constructor.SafeConstructor.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_without_duplicate_keys,
)


def parse_yaml(text: str, *, source: str | Path, last_repeated_key_wins: bool = False) -> Any:
    """Parse one YAML document from text, naming ``source`` in any error.

    Parameters
    ----------
    text : str
        The document.
    source : str | Path
        The file, archive member or process the text came from.
    last_repeated_key_wins : bool
        Read a repeated key as its last value instead of refusing the
        document. For a reader that must make the most of whatever text it
        is handed rather than judge it, such as redacting a record before it
        leaves the machine.

    Returns
    -------
    Any
        Whatever the document holds (a mapping, a list, a scalar), and
        ``None`` for an empty document, as ``yaml.safe_load`` does; the
        caller decides which shapes it accepts.

    Raises
    ------
    DuplicateYamlKeyError
        If a mapping repeats a key and ``last_repeated_key_wins`` is false.
    yaml.YAMLError
        If the document is malformed, including one that uses a list or a
        mapping as a key.
    """

    stream = io.StringIO(text)
    stream.name = str(source)
    loader = _SafeLoaderBase if last_repeated_key_wins else _UniqueKeyLoader
    return yaml.load(stream, Loader=loader)


def read_yaml_document(path: str | Path) -> Any:
    """Read and parse the YAML file at ``path``, whatever the document holds.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    Any
        As :func:`parse_yaml`.

    Raises
    ------
    OSError
        If the file cannot be read.
    UnicodeDecodeError
        If it is not UTF-8.
    yaml.YAMLError
        As :func:`parse_yaml`, including :class:`DuplicateYamlKeyError`.
    """

    return parse_yaml(Path(path).read_bytes().decode("utf-8"), source=path)


def read_yaml_bytes(data: bytes, *, source: str | Path) -> dict[str, Any]:
    """Parse UTF-8 YAML bytes that must hold a mapping; empty reads as ``{}``.

    Parameters
    ----------
    data : bytes
        The document, UTF-8 encoded.
    source : str | Path
        Where the bytes came from, named in errors.

    Returns
    -------
    dict[str, Any]
        The mapping; ``{}`` for an empty document.

    Raises
    ------
    UnicodeDecodeError
        If the bytes are not UTF-8.
    yaml.YAMLError
        As :func:`parse_yaml`, including :class:`DuplicateYamlKeyError`.
    ValueError
        If the document holds something other than a mapping.
    """

    payload = parse_yaml(data.decode("utf-8"), source=source)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"expected YAML mapping at {source}, got {type(payload).__name__}")
    return payload


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read the YAML file at ``path``, which must hold a mapping; empty reads as ``{}``.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    dict[str, Any]
        As :func:`read_yaml_bytes`.

    Raises
    ------
    OSError
        If the file cannot be read.
    UnicodeDecodeError, yaml.YAMLError, ValueError
        As :func:`read_yaml_bytes`.
    """

    return read_yaml_bytes(Path(path).read_bytes(), source=path)


def read_yaml_mapping_or_none(path: str | Path) -> dict[str, Any] | None:
    """The YAML mapping at ``path``, or ``None`` when absent or unreadable.

    For run and field records that a later pass consults opportunistically:
    a missing, truncated, or malformed record carries no usable claim, so the
    caller treats it the same as no record at all.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    dict[str, Any] | None
        The mapping (``{}`` for an empty file); ``None`` when the path is not
        a file or reading it raises any exception.
    """

    record_path = Path(path)
    if not record_path.is_file():
        return None
    try:
        return read_yaml(record_path)
    except Exception:
        return None


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as block-style UTF-8 YAML in insertion order, atomically.

    Parameters
    ----------
    path : str | Path
        The file to replace. It is replaced in one rename, so a reader never
        sees half of it.
    payload : dict[str, Any]
        The mapping, written with the safe dumper: plain scalars, lists and
        mappings only.
    """

    atomic_write_text(
        path,
        yaml.safe_dump(payload, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
