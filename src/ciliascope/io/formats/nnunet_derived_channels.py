"""Sidecar ``derived_channels.yaml`` identifying which derived input plane each
``noNorm`` channel in nnU-Net's ``dataset.json`` carries. Derived planes are exported
under nnU-Net's ``noNorm`` (``NoNormalization``) channel name to preserve their
physical scale. This sidecar keeps ``dataset.json`` in nnU-Net's wire format while
binding every ``noNorm`` index to its ``marker_id``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml_document, write_yaml

#: The file the record is written to, beside the ``dataset.json`` it describes.
DERIVED_CHANNELS_RECORD_NAME = "derived_channels.yaml"
#: nnU-Net v2's channel name for ``NoNormalization``: derived planes are
#: exported under it so they keep their physical scale.
NNUNET_NO_NORM_CHANNEL_NAME = "noNorm"

_RECORD_KEY = "derived_channels"
_ENTRY_FIELDS = frozenset({"index", "marker_id"})


@dataclass(frozen=True)
class DerivedChannel:
    """One ``noNorm`` channel: its position in the channel stack and the plane it carries."""

    index: int
    marker_id: str

    def to_mapping(self) -> dict[str, object]:
        return {"index": self.index, "marker_id": self.marker_id}


def is_no_norm_channel_name(name: str) -> bool:
    """Whether ``name`` is nnU-Net's ``noNorm`` channel name, in any letter case."""

    return str(name).casefold() == NNUNET_NO_NORM_CHANNEL_NAME.casefold()


def no_norm_channel_indices(channel_names: Sequence[str]) -> tuple[int, ...]:
    """The positions in ``channel_names`` that nnU-Net reads as ``noNorm``."""

    return tuple(index for index, name in enumerate(channel_names) if is_no_norm_channel_name(name))


def parse_derived_channels(entries: object, *, source: str | Path) -> tuple[DerivedChannel, ...]:
    """Parse ``entries`` (a sequence of exact ``{index, marker_id}`` mappings) into a
    tuple of :class:`DerivedChannel` sorted by ``index``.

    Raises ``ValueError`` (naming ``source``) if ``entries`` is not a list of exact
    mappings, any ``index`` is a bool, negative, non-int, or duplicate, or any
    ``marker_id`` is empty or has surrounding whitespace.
    """

    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise ValueError(f"{source}: {_RECORD_KEY} must be a list of {{index, marker_id}} mappings")
    channels: list[DerivedChannel] = []
    seen: set[int] = set()
    for position, entry in enumerate(entries):
        where = f"{source}: {_RECORD_KEY}[{position}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be a mapping with index and marker_id")
        keys = set(entry)
        if keys != _ENTRY_FIELDS:
            unknown = sorted(str(key) for key in keys - _ENTRY_FIELDS)
            missing = sorted(_ENTRY_FIELDS - keys)
            raise ValueError(
                f"{where} must hold exactly index and marker_id"
                + (f"; unknown {unknown}" if unknown else "")
                + (f"; missing {missing}" if missing else "")
            )
        index = entry["index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"{where}.index must be a non-negative integer, got {index!r}")
        if index in seen:
            raise ValueError(f"{where}.index {index} is recorded more than once")
        seen.add(index)
        marker_id = entry["marker_id"]
        if not isinstance(marker_id, str) or not marker_id or marker_id != marker_id.strip():
            raise ValueError(
                f"{where}.marker_id must be a non-empty marker id without surrounding "
                f"whitespace, got {marker_id!r}"
            )
        channels.append(DerivedChannel(index=index, marker_id=marker_id))
    return tuple(sorted(channels, key=lambda channel: channel.index))


def require_derived_channels_match(
    channels: Sequence[DerivedChannel],
    channel_names: Sequence[str],
    *,
    source: str | Path,
) -> None:
    """Require one derived plane for every noNorm channel index and no others."""

    recorded = sorted(channel.index for channel in channels)
    expected = list(no_norm_channel_indices(channel_names))
    if recorded != expected:
        raise ValueError(
            f"{source} records derived channels at indices {recorded}, but the channel "
            f"names {list(channel_names)} put {NNUNET_NO_NORM_CHANNEL_NAME!r} channels at "
            f"{expected}; every {NNUNET_NO_NORM_CHANNEL_NAME!r} channel needs exactly one "
            "entry and no other channel may have one"
        )


def write_derived_channels_record(path: str | Path, channels: Sequence[DerivedChannel]) -> None:
    """Validate ``channels`` via :func:`parse_derived_channels` and atomically write
    ``derived_channels`` sorted by index to YAML ``path``.
    """

    ordered = parse_derived_channels(
        [channel.to_mapping() for channel in channels], source=path
    )
    write_yaml(path, {_RECORD_KEY: [channel.to_mapping() for channel in ordered]})


def read_derived_channels_record(path: str | Path) -> tuple[DerivedChannel, ...]:
    """Read ``derived_channels.yaml`` at ``path`` and return its :class:`DerivedChannel`
    entries sorted by index.

    Raises ``ValueError`` if the document is not a mapping with the sole key
    ``derived_channels`` or if entries fail :func:`parse_derived_channels`.
    """

    payload = read_yaml_document(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must hold a mapping with the single key {_RECORD_KEY!r}")
    if set(payload) != {_RECORD_KEY}:
        raise ValueError(
            f"{path} must hold only {_RECORD_KEY!r}, got keys {sorted(str(key) for key in payload)}"
        )
    return parse_derived_channels(payload[_RECORD_KEY], source=path)


def derived_channel_markers_beside(
    dataset_json_path: str | Path, channel_names: Sequence[str]
) -> dict[int, str] | None:
    """Read and validate ``derived_channels.yaml`` beside ``dataset_json_path`` against
    ``channel_names``, returning ``{index: marker_id}`` or ``None`` if the sidecar is
    absent.

    Raises ``ValueError`` if the sidecar is malformed or disagrees with
    ``channel_names``.
    """

    record_path = Path(dataset_json_path).with_name(DERIVED_CHANNELS_RECORD_NAME)
    if not record_path.is_file():
        return None
    channels = read_derived_channels_record(record_path)
    require_derived_channels_match(channels, channel_names, source=record_path)
    return {channel.index: channel.marker_id for channel in channels}


def dataset_json_channel_names(dataset_json_path: str | Path) -> list[str]:
    """Return the ``channel_names`` values of nnU-Net ``dataset_json_path`` ordered by
    integer key, raising ``ValueError`` if ``channel_names`` is missing or has
    non-integer keys.
    """

    dataset_json_path = Path(dataset_json_path)
    payload = read_yaml_document(dataset_json_path)
    raw_names = payload.get("channel_names") if isinstance(payload, Mapping) else None
    if not isinstance(raw_names, Mapping):
        raise ValueError(f"{dataset_json_path} declares no channel_names mapping")
    try:
        ordered_keys = sorted(raw_names, key=lambda key: int(key))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{dataset_json_path} channel_names must be keyed by index") from error
    return [str(raw_names[key]) for key in ordered_keys]


def derived_channels_beside(
    dataset_json_path: str | Path, channel_names: Sequence[str] | None = None
) -> tuple[DerivedChannel, ...]:
    """Return the validated :class:`DerivedChannel` tuple beside ``dataset_json_path``
    (reading ``channel_names`` from it when omitted), or ``()`` when there are no
    ``noNorm`` channels and no sidecar.

    Raises ``ValueError`` if ``noNorm`` channels are declared without a sidecar, or
    if the sidecar is malformed or disagrees with ``channel_names``.
    """

    dataset_json_path = Path(dataset_json_path)
    names = (
        dataset_json_channel_names(dataset_json_path)
        if channel_names is None
        else list(channel_names)
    )
    record_path = dataset_json_path.with_name(DERIVED_CHANNELS_RECORD_NAME)
    if not record_path.is_file():
        no_norm = no_norm_channel_indices(names)
        if no_norm:
            raise ValueError(
                f"{dataset_json_path} declares {NNUNET_NO_NORM_CHANNEL_NAME!r} channels at "
                f"{list(no_norm)} but no {record_path} records which derived plane each is"
            )
        return ()
    channels = read_derived_channels_record(record_path)
    require_derived_channels_match(channels, names, source=record_path)
    return channels


__all__ = [
    "DERIVED_CHANNELS_RECORD_NAME",
    "NNUNET_NO_NORM_CHANNEL_NAME",
    "DerivedChannel",
    "dataset_json_channel_names",
    "derived_channel_markers_beside",
    "derived_channels_beside",
    "is_no_norm_channel_name",
    "no_norm_channel_indices",
    "parse_derived_channels",
    "read_derived_channels_record",
    "require_derived_channels_match",
    "write_derived_channels_record",
]
