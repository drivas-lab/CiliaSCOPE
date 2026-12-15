"""Safe extraction of microscopy metadata from TIFF/OME-TIFF headers.

Only fields that tifffile exposes unambiguously are returned. No
guessing, no fabrication, no path-fragment inference.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import tifffile

from ciliascope.io.calibration.pixel_size_calibration import (
    read_pixel_size_probe_from_ome_xml,
)

__all__ = ["TiffMetadataFields", "extract_tiff_metadata"]

logger = logging.getLogger(__name__)


@dataclass
class TiffMetadataFields:
    """Unambiguous TIFF/OME-TIFF header metadata (``microscope_name``,
    ``objective_name``, ``acquisition_date``, ``channel_names``, ``pixel_size_um`` in
    µm/px) and per-field ``source`` (``"ome_xml"``, ``"imagej_metadata"``, or
    ``"tiff_metadata_baseline"``).
    """

    microscope_name: str | None = None
    objective_name: str | None = None
    acquisition_date: str | None = None
    channel_names: tuple[str, ...] | None = None
    pixel_size_um: float | None = None
    source: dict[str, str] = field(default_factory=dict)


def extract_tiff_metadata(path: Path) -> TiffMetadataFields:
    """Extract safe header metadata from a TIFF without decoding pixels, returning empty
    fields on ``TiffFileError``, ``OSError``, or ``ValueError``. Precedence: OME-XML
    first, ImageJ ``Info`` only if OME yielded nothing, then baseline
    ``DateTime``/``Software`` tags for still-empty fields. It normalizes recognized
    ``acquisition_date`` timestamps to ``YYYY-MM-DD``.
    """
    result = TiffMetadataFields()
    try:
        with tifffile.TiffFile(str(path)) as tif:
            _try_ome_xml(tif, result)
            if not result.source:
                _try_imagej(tif, result)
            _try_tiff_tags(tif, result)
    except (tifffile.TiffFileError, OSError, ValueError):
        # Soft-fail only on the file genuinely being unreadable as a TIFF
        # (corrupt, truncated, not a TIFF, or an I/O failure): such a file
        # carries no metadata and returning empty fields is correct. An
        # unexpected error from a parser is a real defect that must surface
        # rather than silently strip embedded calibration from the format.
        logger.debug(
            "Failed to read TIFF metadata from %s; returning empty fields",
            path,
            exc_info=True,
        )
    if result.acquisition_date is not None:
        result.acquisition_date = _normalize_acquisition_date(
            result.acquisition_date
        )
    return result


def _normalize_acquisition_date(raw: str) -> str:
    """Normalize ISO-8601 or TIFF ``YYYY:MM:DD[ HH:MM:SS]`` timestamps to
    ``YYYY-MM-DD``, returning unrecognized strings unchanged for downstream
    validation.
    """
    from datetime import datetime

    text = raw.strip()
    if not text:
        return text
    # ISO-8601 date or datetime, including a "T" or space separator, fractional
    # seconds, and a trailing "Z" or numeric UTC offset.
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        pass
    # Baseline TIFF DateTime tag, whose date uses colon separators.
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y:%m:%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return text


def _try_ome_xml(tif: tifffile.TiffFile, result: TiffMetadataFields) -> None:
    if not tif.is_ome:
        return
    try:
        ome = tif.ome_metadata
    except Exception:
        return
    if not ome:
        return
    _parse_ome_xml_string(ome, result)


def _parse_ome_xml_string(xml_str: str, result: TiffMetadataFields) -> None:
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return

    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    image = root.find(f"{ns}Image")
    if image is not None:
        # AcquisitionDate is a child element in OME-XML, not an XML attribute.
        # Some non-standard dialects encode it as an attribute; try both.
        acq: str | None = None
        acq_elem = image.find(f"{ns}AcquisitionDate")
        if acq_elem is None:
            acq_elem = image.find("AcquisitionDate")
        if acq_elem is not None and acq_elem.text:
            acq = acq_elem.text.strip() or None
        if acq is None:
            acq = image.get("AcquisitionDate") or image.get("CreationDate") or None
        if acq:
            result.acquisition_date = acq
            result.source["acquisition_date"] = "ome_xml"

    instrument = root.find(f"{ns}Instrument")
    if instrument is not None:
        microscope = instrument.find(f"{ns}Microscope")
        if microscope is not None:
            name = microscope.get("Model") or microscope.get("Manufacturer")
            if name and name.strip():
                result.microscope_name = name.strip()
                result.source["microscope_name"] = "ome_xml"

        objective = instrument.find(f"{ns}Objective")
        if objective is not None:
            parts = []
            model = objective.get("Model")
            if model and model.strip():
                parts.append(model.strip())
            mag = objective.get("NominalMagnification")
            if mag:
                parts.append(f"{mag}x")
            na = objective.get("LensNA")
            if na:
                parts.append(f"NA {na}")
            if parts:
                result.objective_name = " ".join(parts)
                result.source["objective_name"] = "ome_xml"

    _set_ome_pixel_size(xml_str, result)

    pixels = root.find(f".//{ns}Pixels")
    if pixels is not None:
        channels = pixels.findall(f"{ns}Channel")
        names = []
        for ch in channels:
            name = ch.get("Name")
            if name and name.strip():
                names.append(name.strip())
        if names and len(names) == len(channels):
            result.channel_names = tuple(names)
            result.source["channel_names"] = "ome_xml"


def _set_ome_pixel_size(xml_str: str, result: TiffMetadataFields) -> None:
    """Populate ``result.pixel_size_um`` (µm/px, source ``"ome_xml"``) via
    :func:`read_pixel_size_probe_from_ome_xml`, leaving it empty on ``ValueError`` or
    non-positive/non-finite values.
    """
    try:
        probe = read_pixel_size_probe_from_ome_xml(xml_str)
    except ValueError:
        return
    if probe is None:
        return
    value, _precision = probe
    if not math.isfinite(value) or value <= 0:
        return
    result.pixel_size_um = value
    result.source["pixel_size_um"] = "ome_xml"


def _try_imagej(tif: tifffile.TiffFile, result: TiffMetadataFields) -> None:
    if not tif.is_imagej:
        return
    try:
        ij = tif.imagej_metadata
    except Exception:
        return
    if not isinstance(ij, dict):
        return
    info = ij.get("Info")
    if isinstance(info, str) and not result.acquisition_date:
        for line in info.split("\n"):
            if "date" in line.lower() and "=" in line:
                _, _, val = line.partition("=")
                val = val.strip()
                if val:
                    result.acquisition_date = val
                    result.source["acquisition_date"] = "imagej_metadata"
                    break


def _try_tiff_tags(tif: tifffile.TiffFile, result: TiffMetadataFields) -> None:
    if not tif.pages:
        return
    page = tif.pages[0]
    if hasattr(page, "tags"):
        dt_tag = page.tags.get("DateTime")
        if dt_tag is not None and not result.acquisition_date:
            val = dt_tag.value
            if isinstance(val, str) and val.strip():
                result.acquisition_date = val.strip()
                result.source["acquisition_date"] = "tiff_metadata_baseline"

        software_tag = page.tags.get("Software")
        if software_tag is not None and not result.microscope_name:
            val = software_tag.value
            if isinstance(val, str) and val.strip():
                lower = val.strip().lower()
                if any(
                    kw in lower
                    for kw in (
                        "leica",
                        "zeiss",
                        "zen ",
                        "nikon",
                        "olympus",
                        "keyence",
                        "bz-x",
                        "bz-9000",
                    )
                ):
                    result.microscope_name = val.strip()
                    result.source["microscope_name"] = "tiff_metadata_baseline"
