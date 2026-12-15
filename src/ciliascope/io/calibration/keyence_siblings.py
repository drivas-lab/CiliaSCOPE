"""Keyence BZ-X calibration recovery for channel-sibling TIFF groups.

Reads Keyence XML from any agreeing ``_CH###`` sibling that still carries it, or
falls back to the unsuffixed overlay TIFF in the same directory when its first-page
dimensions match the sibling planes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import tifffile

from ciliascope.io.calibration.pixel_size_agreement import resolve_reference_calibration
from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.calibration.pixel_size_file_reads import (
    PixelSizeFileReads,
    file_reads_or_new,
)
from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision
from ciliascope.io.source.channel_conventions import filename_stem


@dataclass(frozen=True)
class KeyenceSiblingCalibrationProbe:
    """Keyence calibration (µm/px), encoding precision, and the sibling or overlay
    ``metadata_path`` it came from.
    """

    calibration: PixelSizeCalibration
    encoding_precision: SourceEncodingPrecision
    metadata_path: Path


_KEYENCE_CHANNEL_SUFFIX_RE = re.compile(r"^(?P<base>.+)_CH(?P<index>\d{3})$")


def _resolve_present_keyence_probes(
    probes: list[tuple[Path, tuple[PixelSizeCalibration, SourceEncodingPrecision]]],
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision]:
    calibration = resolve_reference_calibration(probes)
    assert calibration is not None
    return calibration, probes[0][1][1]


def _keyence_channel_base(paths: tuple[Path, ...]) -> str | None:
    bases: list[str] = []
    for path in paths:
        match = _KEYENCE_CHANNEL_SUFFIX_RE.fullmatch(filename_stem(path.name))
        if match is None:
            return None
        bases.append(match.group("base"))
    unique = set(bases)
    if len(unique) != 1:
        return None
    return bases[0]


def _overlay_shape_matches_sibling_planes(
    overlay_shape: tuple[int, ...],
    sibling_shapes: tuple[tuple[int, ...], ...],
) -> bool:
    if not sibling_shapes or len(set(sibling_shapes)) != 1:
        return False
    channel_shape = sibling_shapes[0]
    if overlay_shape == channel_shape:
        return True
    if len(overlay_shape) >= 3 and len(channel_shape) >= 2:
        plane_shape = tuple(channel_shape[-2:])
        return tuple(overlay_shape[:2]) == plane_shape or tuple(overlay_shape[-2:]) == plane_shape
    return False


def _adjacent_keyence_overlay_for_sibling_group(
    source_paths: tuple[Path, ...],
    file_reads: PixelSizeFileReads,
) -> Path | None:
    if not source_paths:
        return None
    parents = {path.parent for path in source_paths}
    suffixes = {path.suffix.lower() for path in source_paths}
    if len(parents) != 1 or len(suffixes) != 1:
        return None
    base = _keyence_channel_base(source_paths)
    if base is None:
        return None
    candidate = source_paths[0].with_name(f"{base}{source_paths[0].suffix}")
    if not candidate.is_file():
        return None
    try:
        overlay_shape = file_reads.reading(candidate).first_page_shape()
        sibling_shapes = tuple(
            file_reads.reading(path).first_page_shape() for path in source_paths
        )
    except (OSError, ValueError, tifffile.TiffFileError):
        return None
    if not _overlay_shape_matches_sibling_planes(overlay_shape, sibling_shapes):
        return None
    return candidate


def read_keyence_calibration_for_sibling_group(
    source_paths: tuple[Path, ...],
    *,
    file_reads: PixelSizeFileReads | None = None,
) -> KeyenceSiblingCalibrationProbe | None:
    """Recover Keyence calibration for a field's channel-sibling TIFFs, or return
    ``None``. Checks siblings first (all carrying Keyence XML must agree, else raises
    ``CiliaScopeError`` with ``INTRA_CHANNEL_CALIBRATION_DISAGREEMENT``). If none
    carries Keyence XML, falls back to ``<base><suffix>`` when every path matches
    ``<base>_CH###`` in one directory/suffix and the overlay shape matches the
    siblings.
    """

    reads = file_reads_or_new(file_reads)
    paths = tuple(Path(path) for path in source_paths)
    sibling_probes: list[
        tuple[Path, tuple[PixelSizeCalibration, SourceEncodingPrecision]]
    ] = []
    for path in paths:
        result = reads.reading(path).keyence()
        if result is not None:
            sibling_probes.append(
                (path, (result.calibration, result.encoding_precision))
            )
    if sibling_probes:
        calibration, precision = _resolve_present_keyence_probes(sibling_probes)
        return KeyenceSiblingCalibrationProbe(
            calibration=calibration,
            encoding_precision=precision,
            metadata_path=sibling_probes[0][0],
        )

    overlay = _adjacent_keyence_overlay_for_sibling_group(paths, reads)
    if overlay is None:
        return None
    result = reads.reading(overlay).keyence()
    if result is None:
        return None
    return KeyenceSiblingCalibrationProbe(
        calibration=result.calibration,
        encoding_precision=result.encoding_precision,
        metadata_path=overlay,
    )
