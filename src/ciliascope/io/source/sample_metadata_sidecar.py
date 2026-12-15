"""Reader for optional ``sample_metadata.yaml`` sidecars carrying cohort metadata and
optional pixel-size calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.calibration.source_encoding_precision import (
    SourceEncodingPrecision,
    yaml_pixel_size_source_token,
)
from ciliascope.io.yaml_files import parse_yaml

# Fields accepted from the sidecar; matches the cohort-metadata fields
# on SamplePackage. Keys not in this set (other than ``pixel_size_um``)
# are ignored.
_SIDECAR_FIELDS: frozenset[str] = frozenset(
    {
        "condition",
        "replicate",
        "position",
        "objective",
        "acquisition_date",
        "glucose_mM",
        "insulin_nM",
        "microscope",
        "protocol",
        "cell_line",
    }
)

_SIDECAR_FILENAME = "sample_metadata.yaml"


@dataclass(frozen=True)
class SidecarCalibration:
    """Pixel size (µm/px) and decimal-string ``SourceEncodingPrecision`` parsed from
    ``sample_metadata.yaml``.
    """

    pixel_size_um: float
    encoding_precision: SourceEncodingPrecision


@dataclass(frozen=True)
class SidecarMetadata:
    """Recognised cohort ``fields`` (string values), ``sources`` (all ``"sidecar"``),
    and optional ``calibration`` from ``sample_metadata.yaml``.
    """

    fields: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    calibration: SidecarCalibration | None = None


def read_sidecar(folder_or_tiff_path: str | Path) -> SidecarMetadata:
    """Read cohort fields and calibration beside a TIFF or in the given folder. Preserve
    decimal precision in µm/px. Reject duplicate keys, integer or exponential pixel
    sizes and nonpositive values. Missing and non-mapping files give empty metadata.
    """
    path = Path(folder_or_tiff_path)
    sidecar_path: Path
    if path.is_dir():
        sidecar_path = path / _SIDECAR_FILENAME
    else:
        sidecar_path = path.parent / _SIDECAR_FILENAME

    if not sidecar_path.exists():
        return SidecarMetadata()

    raw_text = sidecar_path.read_text(encoding="utf-8")
    try:
        raw = parse_yaml(raw_text, source=sidecar_path)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"The sample_metadata.yaml in {sidecar_path.parent.name} is not "
            "valid YAML."
        ) from exc

    if not isinstance(raw, dict):
        return SidecarMetadata()

    fields: dict[str, str] = {}
    sources: dict[str, str] = {}
    for key in _SIDECAR_FIELDS:
        value = raw.get(key)
        if value is None:
            continue
        str_value = str(value)
        if not str_value.strip():
            continue
        fields[key] = str_value
        sources[key] = "sidecar"

    calibration = _resolve_calibration(raw, raw_text, sidecar_path)

    return SidecarMetadata(fields=fields, sources=sources, calibration=calibration)


def _resolve_calibration(
    raw: dict,
    raw_text: str,
    sidecar_path: Path,
) -> SidecarCalibration | None:
    """Parse optional ``pixel_size_um`` from ``raw``/``raw_text`` into
    :class:`SidecarCalibration`, returning ``None`` if absent/null or raising
    ``ValueError`` if not a positive finite plain decimal.
    """

    if "pixel_size_um" not in raw:
        return None
    raw_value = raw["pixel_size_um"]
    if raw_value is None:
        return None
    stated = (
        f"The sample_metadata.yaml in {sidecar_path.parent.name} states "
        "the pixel size as"
    )
    value_str = yaml_pixel_size_source_token(raw_value, raw_text)
    if value_str is None:
        raise ValueError(
            f"{stated} {raw_value}, which is not written as a decimal number."
        )
    try:
        pixel_size_um = float(value_str)
    except ValueError as err:
        raise ValueError(f"{stated} {value_str}, which is not a number.") from err
    if pixel_size_um <= 0:
        raise ValueError(f"{stated} {value_str}, which is not positive.")
    try:
        precision = SourceEncodingPrecision.from_decimal_string(value_str)
    except ValueError as err:
        raise ValueError(
            f"{stated} {value_str}, which is not a plain decimal number."
        ) from err
    return SidecarCalibration(
        pixel_size_um=pixel_size_um,
        encoding_precision=precision,
    )


def pixel_size_probe_from_sidecar(
    sidecar: SidecarMetadata,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """Wrap ``sidecar.calibration`` as a
    ``(PixelSizeCalibration(source="sample_metadata_yaml"),
    SourceEncodingPrecision)`` probe, or return ``None``.
    """

    if sidecar.calibration is None:
        return None
    calibration = PixelSizeCalibration(
        pixel_size_um=float(sidecar.calibration.pixel_size_um),
        source="sample_metadata_yaml",
    )
    return (calibration, sidecar.calibration.encoding_precision)
