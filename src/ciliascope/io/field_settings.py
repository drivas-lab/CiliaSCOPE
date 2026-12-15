"""What a person decided about an image of a folder run before it has a package.

A folder run stores an image's masks as a sample package under
``<output_dir>/fields/<sample_id>/package/``, and that package carries the
image's pixel size and the stain of each channel with them. An image nobody
has found objects in or drawn on has no package, yet a person may already
have set its pixel size, or named the stain of one of its channels, on the
Load images tab. Those decisions are kept in ``field_settings.yaml`` beside
where the package goes, so that they hold when the image is opened again
and a folder run planned from the folder reads them.

:func:`write_field_settings` holds the file's key-by-key specification;
:func:`read_field_settings` reads it back as :class:`FieldSettings`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args

from ciliascope.contracts.channels import MarkerIdSource
from ciliascope.contracts.provenance import PIXEL_SIZE_SOURCE_VALUES
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    ChosenPixelSize,
    KeptPixelSize,
    recorded_pixel_size_decision,
)
from ciliascope.io.folder_run_layout import FIELD_SETTINGS_NAME, NamedForTheImage
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml
from ciliascope.knowledge.channels.input_bindings import is_cilium_stain
from ciliascope.knowledge.declared_markers import (
    CARRIED_MARKERS_KEY,
    DeclaredMarkers,
    carried_marker_entries_payload,
    local_declared_markers,
    read_carried_marker_entries,
)
from ciliascope.knowledge.markers import MarkerLibraryEntry

_MARKER_ID_SOURCES: tuple[str, ...] = get_args(MarkerIdSource)


@dataclass(frozen=True)
class FieldSettings:
    """Per-image choices before packaging. Record a pixel size (µm/px) and its source
    together. Excluded channel positions cannot also have stains or serve as model
    inputs.
    """

    pixel_size_um: float | None = None
    pixel_size_um_source: str | None = None
    pixel_size_um_cross_checked_sources: tuple[str, ...] = ()
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(
        default_factory=dict
    )
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None
    channel_marker_ids: Mapping[str, str] = field(default_factory=dict)
    channel_marker_sources: Mapping[str, str] = field(default_factory=dict)
    channels_not_measured: tuple[str, ...] = ()
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    cilium_model_channel: str | None = None
    basal_body_suggestion_disabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.marker_entries, tuple) or not all(
            isinstance(entry, MarkerLibraryEntry) for entry in self.marker_entries
        ):
            raise TypeError("marker_entries must be a tuple of MarkerLibraryEntry")
        if (self.pixel_size_um is None) != (self.pixel_size_um_source is None):
            raise ValueError("a pixel size is recorded with its source, or neither is recorded")
        if self.pixel_size_um is not None and not float(self.pixel_size_um) > 0:
            raise ValueError(f"pixel_size_um must be positive, got {self.pixel_size_um!r}")
        if (
            self.pixel_size_um_source is not None
            and self.pixel_size_um_source not in PIXEL_SIZE_SOURCE_VALUES
        ):
            raise ValueError(f"unknown pixel_size_um_source {self.pixel_size_um_source!r}")
        if self.pixel_size_um_source == FOLDER_PIXEL_SIZE_SOURCE:
            raise ValueError(
                "the folder's pixel size is kept in the folder's record, not per image"
            )
        if set(self.channel_marker_ids) != set(self.channel_marker_sources):
            raise ValueError("every recorded channel marker is recorded with its source")
        for key, source in self.channel_marker_sources.items():
            if not str(key).isdigit():
                raise ValueError(f"channel position must be a whole number, got {key!r}")
            if source not in _MARKER_ID_SOURCES:
                raise ValueError(f"unknown channel marker source {source!r}")
        for key in self.channels_not_measured:
            if not str(key).isdigit():
                raise ValueError(f"channel position must be a whole number, got {key!r}")
            if str(key) in self.channel_marker_ids:
                raise ValueError(f"channel {key} is both named and declared not measured")
        named = self.cilium_model_channel
        if named is not None:
            if not isinstance(named, str) or not named.isdigit():
                raise ValueError(
                    "the channel the cilium model reads is named by its position, "
                    f"got {named!r}"
                )
            if named in {str(key) for key in self.channels_not_measured}:
                raise ValueError(
                    f"channel {named} is both named as the one the cilium model reads "
                    "and declared not measured"
                )
        object.__setattr__(
            self,
            "channels_not_measured",
            tuple(sorted({str(key) for key in self.channels_not_measured}, key=int)),
        )

    def is_empty(self) -> bool:
        """Whether nothing is decided, so the image needs no record."""

        return (
            self.pixel_size_um is None
            and not self.channel_marker_ids
            and not self.channels_not_measured
            and self.cilium_model_channel is None
            and not self.basal_body_suggestion_disabled
        )

    def named_for_the_image(self) -> NamedForTheImage:
        """The channel decisions this record holds, by channel position."""

        return NamedForTheImage(
            markers={
                int(key): (marker_id, self.channel_marker_sources[key])
                for key, marker_id in self.channel_marker_ids.items()
            },
            not_measured=frozenset(int(key) for key in self.channels_not_measured),
            cilium_model_channel=(
                None if self.cilium_model_channel is None else int(self.cilium_model_channel)
            ),
        )

    def pixel_size_decision(self) -> KeptPixelSize | ChosenPixelSize | None:
        """The pixel-size decision recorded, as a folder plan takes one.

        Returns
        -------
        KeptPixelSize | ChosenPixelSize | None
            The decision, read the same way as a stored package's pixel size
            (:func:`ciliascope.io.calibration.pixel_size_probes.recorded_pixel_size_decision`);
            ``None`` when no pixel size is recorded.
        """

        if self.pixel_size_um is None or self.pixel_size_um_source is None:
            return None
        return recorded_pixel_size_decision(
            float(self.pixel_size_um),
            self.pixel_size_um_source,
            self.pixel_size_um_cross_checked_sources,
            self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px,
            self.pixel_size_um_cross_checked_stated_um_per_px,
        )


def field_settings_path(field_dir: str | Path) -> Path:
    """The path of the settings record in an image's run directory."""
    return Path(field_dir) / FIELD_SETTINGS_NAME


def read_field_settings(field_dir: str | Path) -> FieldSettings | None:
    """Read pre-package decisions from field_settings.yaml in field_dir, returning None
    if the file is absent or its decision fields are malformed.

    Raises CarriedMarkerDefinitionRefused if carried marker definitions under markers
    cannot be read, since dropping them would alter the meaning of named stains.
    """

    path = field_settings_path(field_dir)
    payload = read_yaml_mapping_or_none(path)
    if payload is None:
        return None
    entries = read_carried_marker_entries(
        payload.get(CARRIED_MARKERS_KEY), source=f"the record of settings {path}"
    )
    try:
        settings = _settings_from_payload(payload)
    except (TypeError, ValueError):
        return None
    return replace(settings, marker_entries=entries)


def write_field_settings(
    field_dir: str | Path,
    sample_id: str,
    settings: FieldSettings,
    *,
    declared: DeclaredMarkers | None = None,
) -> None:
    """Write only per-image decisions atomically to field_settings.yaml. Keep shared
    folder settings and file-derived values out of this record.

    Store sample_id, pixel_size_um (µm/px) with pixel_size_um_source and any
    cross-check evidence. Key channel_marker_ids and channel_marker_sources by
    position as text. Record deliberate omissions in channels_not_measured. An
    explicit cilium_model_channel overrides the folder choice. Preserve any
    basal_body_suggestion_disabled flag and carry nonstandard definitions in markers.
    Clear the file for empty settings. Refuse conflicting or unreadable marker
    definitions.
    """

    path = field_settings_path(field_dir)
    if settings.is_empty():
        path.unlink(missing_ok=True)
        return
    on_disk = read_yaml_mapping_or_none(path)
    already_carried = (
        ()
        if on_disk is None
        else read_carried_marker_entries(
            on_disk.get(CARRIED_MARKERS_KEY), source=f"the record of settings {path}"
        )
    )
    library = (local_declared_markers() if declared is None else declared).with_carried_entries(
        (*settings.marker_entries, *already_carried), scope=f"the record of settings {path}"
    )
    named_marker = settings.channel_marker_ids.get(settings.cilium_model_channel or "")
    if named_marker is not None and not is_cilium_stain(named_marker, library.library):
        raise ValueError(
            f"channel {settings.cilium_model_channel} is named as the one the cilium model "
            f"reads but carries {named_marker!r}, which is not a cilium stain"
        )
    carried = library.entries_to_carry(settings.channel_marker_ids.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, _payload(sample_id, replace(settings, marker_entries=carried)))


def _payload(sample_id: str, settings: FieldSettings) -> dict[str, Any]:
    payload: dict[str, Any] = {"sample_id": str(sample_id)}
    if settings.pixel_size_um is not None:
        payload["pixel_size_um"] = float(settings.pixel_size_um)
        payload["pixel_size_um_source"] = settings.pixel_size_um_source
        if settings.pixel_size_um_cross_checked_sources:
            payload["pixel_size_um_cross_checked_sources"] = list(
                settings.pixel_size_um_cross_checked_sources
            )
        if settings.pixel_size_um_cross_checked_stated_um_per_px:
            payload["pixel_size_um_cross_checked_stated_um_per_px"] = {
                str(source): float(value)
                for source, value in settings.pixel_size_um_cross_checked_stated_um_per_px.items()
            }
        drift = settings.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        if drift is not None:
            payload["pixel_size_um_cross_check_drift_warning_absolute_um_per_px"] = float(drift)
    if settings.channel_marker_ids:
        order = sorted(settings.channel_marker_ids, key=int)
        payload["channel_marker_ids"] = {
            key: str(settings.channel_marker_ids[key]) for key in order
        }
        payload["channel_marker_sources"] = {
            key: str(settings.channel_marker_sources[key]) for key in order
        }
    if settings.channels_not_measured:
        payload["channels_not_measured"] = list(settings.channels_not_measured)
    if settings.cilium_model_channel is not None:
        payload["cilium_model_channel"] = settings.cilium_model_channel
    if settings.basal_body_suggestion_disabled:
        payload["basal_body_suggestion_disabled"] = True
    if settings.marker_entries:
        payload[CARRIED_MARKERS_KEY] = carried_marker_entries_payload(settings.marker_entries)
    return payload


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _text_mapping(value: object, name: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {value!r}")
    return {str(key): str(item) for key, item in value.items()}


def _settings_from_payload(payload: Mapping[str, Any]) -> FieldSettings:
    size = payload.get("pixel_size_um")
    source = payload.get("pixel_size_um_source")
    cross_checked = payload.get("pixel_size_um_cross_checked_sources") or ()
    if not isinstance(cross_checked, (list, tuple)):
        raise TypeError("pixel_size_um_cross_checked_sources must be a list")
    stated = payload.get("pixel_size_um_cross_checked_stated_um_per_px") or {}
    if not isinstance(stated, Mapping):
        raise TypeError("pixel_size_um_cross_checked_stated_um_per_px must be a mapping")
    drift = payload.get("pixel_size_um_cross_check_drift_warning_absolute_um_per_px")
    if source is not None and not isinstance(source, str):
        raise TypeError("pixel_size_um_source must be text")
    not_measured = payload.get("channels_not_measured") or ()
    if not isinstance(not_measured, (list, tuple)):
        raise TypeError("channels_not_measured must be a list")
    named = payload.get("cilium_model_channel")
    if named is not None and not isinstance(named, str):
        raise TypeError("cilium_model_channel must be a channel position as text")
    skip = payload.get("basal_body_suggestion_disabled", False)
    if not isinstance(skip, bool):
        raise TypeError("basal_body_suggestion_disabled must be true or false")
    return FieldSettings(
        pixel_size_um=None if size is None else _number(size, "pixel_size_um"),
        pixel_size_um_source=source,
        pixel_size_um_cross_checked_sources=tuple(str(item) for item in cross_checked),
        pixel_size_um_cross_checked_stated_um_per_px={
            str(key): _number(value, "pixel_size_um_cross_checked_stated_um_per_px")
            for key, value in stated.items()
        },
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            None
            if drift is None
            else _number(drift, "pixel_size_um_cross_check_drift_warning_absolute_um_per_px")
        ),
        channel_marker_ids=_text_mapping(payload.get("channel_marker_ids"), "channel_marker_ids"),
        channel_marker_sources=_text_mapping(
            payload.get("channel_marker_sources"), "channel_marker_sources"
        ),
        channels_not_measured=tuple(str(item) for item in not_measured),
        cilium_model_channel=named,
        basal_body_suggestion_disabled=skip,
    )


__all__ = [
    "FIELD_SETTINGS_NAME",
    "FieldSettings",
    "field_settings_path",
    "read_field_settings",
    "write_field_settings",
]
