"""Reader for delivered ``annotation.yaml`` manifests (source channel basenames, mask
layout, calibrated pixel size, and cilium-to-nucleus associations).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml

from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.calibration.source_encoding_precision import (
    SourceEncodingPrecision,
    yaml_pixel_size_source_token,
)
from ciliascope.io.source.channel_naming import channel_filename_matches_registered_convention
from ciliascope.io.yaml_files import parse_yaml

_AnnotationSchema = Literal["c00_c01", "nucleus_cilia"]


class AnnotationYamlMalformed(Exception):
    """Raised when an existing ``annotation.yaml`` fails parsing or schema validation,
    distinct from ``None`` when no manifest is present.
    """


@dataclass(frozen=True)
class AnnotationAssociation:
    """One cilium-to-nucleus assignment: ``cilium_id`` (ids may be non-contiguous),
    parent ``nucleus_id`` (``None`` for an orphan cilium), and sub-pixel anchor
    ``base_row_px`` / ``base_col_px`` in image pixels.
    """

    cilium_id: int
    nucleus_id: int | None
    base_row_px: float
    base_col_px: float


@dataclass(frozen=True)
class AnnotationMaskLayout:
    """Resolved paths to delivered masks: ``int16`` cilia instance TIFF, ``int16``
    nuclei semantic TIFF, and ``nuclei_instances_dir`` (validated as a directory of
    per-nucleus ``<NNN>.tif`` masks).
    """

    cilia_instance_label_map_tif: Path
    nuclei_semantic_label_map_tif: Path
    nuclei_instances_dir: Path


@dataclass(frozen=True)
class AnnotationManifest:
    """Delivered annotation metadata and resolved masks. Use enumerated channel
    filenames to identify annotated channels. Declared counts may differ from label
    counts, since the cilium count records the maximum ID.
    """

    sample_id: str
    nucleus_channel_filename: str
    cilia_channel_filename: str
    pixel_size_um: float
    pixel_size_encoding_precision: SourceEncodingPrecision
    declared_num_nuclei: int
    declared_num_cilia: int
    masks: AnnotationMaskLayout
    associations: tuple[AnnotationAssociation, ...]
    annotator: str | None
    exported_at: datetime | None
    source_files_schema: _AnnotationSchema
    enumerated_channel_filenames: tuple[str, ...]
    on_disk_channel_files_unreferenced: tuple[str, ...]


def _locate_annotation_yaml(folder: Path) -> Path | None:
    """Return ``<folder>/annotations/annotation.yaml`` if present, else the first
    ``<folder>/annotations/<entry>/annotation.yaml`` in sorted order, or ``None``.
    """

    annotations_dir = folder / "annotations"
    if not annotations_dir.is_dir():
        return None
    flat_path = annotations_dir / "annotation.yaml"
    if flat_path.is_file():
        return flat_path
    for entry in sorted(annotations_dir.iterdir()):
        if entry.is_dir():
            nested_path = entry / "annotation.yaml"
            if nested_path.is_file():
                return nested_path
    return None


def _parse_yaml_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _parse_yaml(path: Path, text: str) -> dict:
    try:
        raw = parse_yaml(text, source=path)
    except yaml.YAMLError as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {path} could not be parsed: {err}"
        ) from err
    if not isinstance(raw, dict):
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {path} did not parse to a mapping (got "
            f"{type(raw).__name__})"
        )
    return raw


def _basename_of(value: object) -> str:
    """Return only the filename basename of a recorded ``source_files`` path, discarding
    machine-specific directories.
    """

    return Path(str(value)).name


def _resolve_source_files(
    raw_source_files: dict,
    path: Path,
) -> tuple[str, str, _AnnotationSchema, tuple[str, ...]]:
    """Resolve ``source_files`` (``nucleus_channel``/``cilia_channel`` or
    ``C00``/``C01``) to ``(nucleus_basename, cilia_basename, schema, enumeration)``.
    Raises :exc:`AnnotationYamlMalformed` for ``cilium_channel`` or unknown keys.
    """

    if "cilium_channel" in raw_source_files:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {path} uses 'cilium_channel' (singular); "
            "the documented key is 'cilia_channel' (plural). Refusing to "
            "silently coerce: the singular form is not a known schema "
            "variant and a silent fallback would let later deliveries "
            "drift further from the contract."
        )
    if "nucleus_channel" in raw_source_files and "cilia_channel" in raw_source_files:
        nucleus_basename = _basename_of(raw_source_files["nucleus_channel"])
        cilia_basename = _basename_of(raw_source_files["cilia_channel"])
        return (
            nucleus_basename,
            cilia_basename,
            "nucleus_cilia",
            (nucleus_basename, cilia_basename),
        )
    if "C00" in raw_source_files and "C01" in raw_source_files:
        c00_basename = _basename_of(raw_source_files["C00"])
        c01_basename = _basename_of(raw_source_files["C01"])
        return (
            c00_basename,
            c01_basename,
            "c00_c01",
            (c00_basename, c01_basename),
        )
    raise AnnotationYamlMalformed(
        f"annotation.yaml at {path} carries no recognized source_files "
        "schema: expected either 'nucleus_channel'/'cilia_channel' or "
        f"'C00'/'C01'; got keys {sorted(raw_source_files)!r}"
    )


def _resolve_mask_layout(
    raw_masks: dict,
    annotation_path: Path,
) -> AnnotationMaskLayout:
    """Parse the ``masks`` block; validate per-field on-disk shape."""

    annotation_root = annotation_path.parent
    try:
        cilia_value = raw_masks["cilia"]
        nuclei_semantic_value = raw_masks["nuclei_semantic"]
        nuclei_instances_value = raw_masks["nuclei_instances"]
    except KeyError as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing a required "
            f"masks key: {err}"
        ) from err

    cilia_path = annotation_root / str(cilia_value)
    nuclei_semantic_path = annotation_root / str(nuclei_semantic_value)
    nuclei_instances_path = annotation_root / str(nuclei_instances_value).rstrip("/")

    if not nuclei_instances_path.is_dir():
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} declares nuclei_instances "
            f"as {nuclei_instances_value!r}, but the resolved path "
            f"{nuclei_instances_path} is not a directory (the field is a "
            "per-nucleus mask directory, not a single mask file)."
        )

    return AnnotationMaskLayout(
        cilia_instance_label_map_tif=cilia_path,
        nuclei_semantic_label_map_tif=nuclei_semantic_path,
        nuclei_instances_dir=nuclei_instances_path,
    )


def _resolve_associations(
    raw_associations: object,
    annotation_path: Path,
) -> tuple[AnnotationAssociation, ...]:
    if raw_associations is None:
        return ()
    if not isinstance(raw_associations, list):
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} associations must be a "
            f"list; got {type(raw_associations).__name__}"
        )
    parsed: list[AnnotationAssociation] = []
    for index, entry in enumerate(raw_associations):
        if not isinstance(entry, dict):
            raise AnnotationYamlMalformed(
                f"annotation.yaml at {annotation_path} associations[{index}] "
                f"must be a mapping; got {type(entry).__name__}"
            )
        try:
            cilium_id = int(entry["cilium_id"])
            base_row_px = float(entry["base_row_px"])
            base_col_px = float(entry["base_col_px"])
        except (KeyError, TypeError, ValueError) as err:
            raise AnnotationYamlMalformed(
                f"annotation.yaml at {annotation_path} associations[{index}] "
                f"is missing or has malformed numeric fields: {err}"
            ) from err
        raw_nucleus_id = entry.get("nucleus_id")
        if raw_nucleus_id is None:
            nucleus_id: int | None = None
        else:
            try:
                nucleus_id = int(raw_nucleus_id)
            except (TypeError, ValueError) as err:
                raise AnnotationYamlMalformed(
                    f"annotation.yaml at {annotation_path} "
                    f"associations[{index}].nucleus_id must be null or an "
                    f"integer; got {raw_nucleus_id!r}"
                ) from err
        parsed.append(
            AnnotationAssociation(
                cilium_id=cilium_id,
                nucleus_id=nucleus_id,
                base_row_px=base_row_px,
                base_col_px=base_col_px,
            )
        )
    return tuple(parsed)


def _resolve_pixel_size(
    raw: dict,
    raw_text: str,
    annotation_path: Path,
) -> tuple[float, SourceEncodingPrecision]:
    if "pixel_size_um" not in raw:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing pixel_size_um"
        )
    raw_value = raw["pixel_size_um"]
    if raw_value is None:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} has pixel_size_um: null"
        )
    value_str = yaml_pixel_size_source_token(raw_value, raw_text)
    if value_str is None:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} pixel_size_um is not a "
            f"recognized decimal encoding; got {raw_value!r}"
        )
    try:
        pixel_size_um = float(value_str)
    except ValueError as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} pixel_size_um is not "
            f"numeric: {raw_value!r}"
        ) from err
    if pixel_size_um <= 0:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} pixel_size_um must be "
            f"positive; got {pixel_size_um!r}"
        )
    try:
        precision = SourceEncodingPrecision.from_decimal_string(value_str)
    except ValueError as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} pixel_size_um encoding "
            f"{value_str!r} is not a plain decimal: {err}"
        ) from err
    return pixel_size_um, precision


def _resolve_declared_int(
    raw: dict,
    key: str,
    annotation_path: Path,
) -> int:
    if key not in raw:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing {key!r}"
        )
    value = raw[key]
    try:
        return int(value)
    except (TypeError, ValueError) as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} {key!r} is not an integer: "
            f"{value!r}"
        ) from err


def _resolve_annotator(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_exported_at(value: object, annotation_path: Path) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError as err:
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} exported_at is not an "
            f"ISO-8601 datetime: {value!r}"
        ) from err


def _enumerate_unreferenced_channels(
    sample_folder: Path,
    enumerated: tuple[str, ...],
) -> tuple[str, ...]:
    """Return sorted ``.tif``/``.tiff`` basenames in ``sample_folder`` that match a
    registered channel-naming convention (excluding non-channel siblings like
    ``_overlay``) and are absent from ``enumerated``.
    """

    if not sample_folder.is_dir():
        return ()
    enumerated_set = set(enumerated)
    unreferenced: list[str] = []
    for entry in sample_folder.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in (".tif", ".tiff"):
            continue
        if not channel_filename_matches_registered_convention(entry.stem):
            continue
        basename = entry.name
        if basename in enumerated_set:
            continue
        unreferenced.append(basename)
    return tuple(sorted(unreferenced))


def read_annotation_manifest(folder: Path) -> AnnotationManifest | None:
    """Read annotations/annotation.yaml or the first matching subfolder in sorted order.
    Keep source basenames and decimal precision of the pixel size (µm/px). Return
    None for an absent file and raise AnnotationYamlMalformed for invalid content.
    """

    folder = Path(folder)
    annotation_path = _locate_annotation_yaml(folder)
    if annotation_path is None:
        return None

    raw_text = _parse_yaml_text(annotation_path)
    raw = _parse_yaml(annotation_path, raw_text)

    sample_id = raw.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing or has empty "
            f"sample_id: {sample_id!r}"
        )

    raw_source_files = raw.get("source_files")
    if not isinstance(raw_source_files, dict):
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing the "
            "'source_files' block"
        )
    nucleus_basename, cilia_basename, schema, enumeration = _resolve_source_files(
        raw_source_files, annotation_path
    )

    raw_masks = raw.get("masks")
    if not isinstance(raw_masks, dict):
        raise AnnotationYamlMalformed(
            f"annotation.yaml at {annotation_path} is missing the 'masks' block"
        )
    masks = _resolve_mask_layout(raw_masks, annotation_path)

    pixel_size_um, encoding_precision = _resolve_pixel_size(
        raw, raw_text, annotation_path
    )
    declared_num_nuclei = _resolve_declared_int(raw, "num_nuclei", annotation_path)
    declared_num_cilia = _resolve_declared_int(raw, "num_cilia", annotation_path)
    associations = _resolve_associations(raw.get("associations"), annotation_path)
    annotator = _resolve_annotator(raw.get("annotator"))
    exported_at = _resolve_exported_at(raw.get("exported_at"), annotation_path)

    return AnnotationManifest(
        sample_id=sample_id.strip(),
        nucleus_channel_filename=nucleus_basename,
        cilia_channel_filename=cilia_basename,
        pixel_size_um=pixel_size_um,
        pixel_size_encoding_precision=encoding_precision,
        declared_num_nuclei=declared_num_nuclei,
        declared_num_cilia=declared_num_cilia,
        masks=masks,
        associations=associations,
        annotator=annotator,
        exported_at=exported_at,
        source_files_schema=schema,
        enumerated_channel_filenames=enumeration,
        on_disk_channel_files_unreferenced=_enumerate_unreferenced_channels(
            folder, enumeration
        ),
    )


def pixel_size_probe_from_manifest(
    manifest: AnnotationManifest,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision]:
    """Wrap ``manifest.pixel_size_um`` (source ``"annotation_yaml"``) and
    ``manifest.pixel_size_encoding_precision`` into a ``(PixelSizeCalibration,
    SourceEncodingPrecision)`` probe tuple.
    """

    calibration = PixelSizeCalibration(
        pixel_size_um=float(manifest.pixel_size_um),
        source="annotation_yaml",
    )
    return (calibration, manifest.pixel_size_encoding_precision)


__all__ = [
    "AnnotationAssociation",
    "AnnotationManifest",
    "AnnotationMaskLayout",
    "AnnotationYamlMalformed",
    "pixel_size_probe_from_manifest",
    "read_annotation_manifest",
]
