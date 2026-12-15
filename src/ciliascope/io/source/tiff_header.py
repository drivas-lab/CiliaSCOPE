"""TIFF header facts used by calibration and image-loader selection.

Only TIFF metadata is read; this module does not depend on image loaders
or calibration resolution.
"""

from __future__ import annotations

import struct
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import tifffile


@dataclass(frozen=True)
class TiffHeaderFacts:
    """Header facts read in one TIFF open: ``has_ome_metadata``, primary
    ``series_shape``/``series_axes`` (``None`` if unreadable), ``series_count``, and
    OME ``ome_channel_count`` (``SizeC``).
    """

    has_ome_metadata: bool
    series_shape: tuple[int, ...] | None
    series_axes: str | None
    series_count: int = 1
    ome_channel_count: int | None = None


# What reading a file that is not a TIFF, or a TIFF whose header is damaged,
# raises: tifffile's own format error, the OS errors of a vanished or
# truncated file, and the value/index/key errors a malformed directory entry
# produces. A permission error is excluded on purpose: an unreadable file is
# not "some other format", and the user needs to hear about it.
UNREADABLE_TIFF_ERRORS = (
    tifffile.TiffFileError,
    FileNotFoundError,
    IsADirectoryError,
    EOFError,
    ValueError,
    IndexError,
    KeyError,
    struct.error,
)


def read_tiff_header_facts(
    path: str | Path, *, open_file: tifffile.TiffFile | None = None,
) -> TiffHeaderFacts | None:
    """Read :class:`TiffHeaderFacts` in one open (reusing ``open_file`` if provided),
    returning ``None`` on :data:`UNREADABLE_TIFF_ERRORS` or other non-permission
    ``OSError``.

    Propagates ``PermissionError`` so access denial is not misclassified as a
    non-TIFF.
    """

    try:
        opened = nullcontext(open_file) if open_file is not None else tifffile.TiffFile(str(path))
        with opened as tif:
            ome_xml = tif.ome_metadata
            has_ome = bool(ome_xml)
            ome_channel_count = _ome_size_c(ome_xml) if has_ome else None
            try:
                series = tif.series[0]
                shape = tuple(int(s) for s in series.shape)
                axes = str(series.axes)
                series_count = len(tif.series)
            except UNREADABLE_TIFF_ERRORS:
                shape = None
                axes = None
                series_count = 1
    except UNREADABLE_TIFF_ERRORS:
        return None
    except OSError as err:
        if isinstance(err, PermissionError):
            raise
        return None
    return TiffHeaderFacts(
        has_ome_metadata=has_ome,
        series_shape=shape,
        series_axes=axes,
        series_count=series_count,
        ome_channel_count=ome_channel_count,
    )


def _ome_size_c(ome_xml: str | None) -> int | None:
    """Parse positive integer ``SizeC`` from the first ``<Pixels>`` element of
    ``ome_xml``, or return ``None``.
    """

    if not ome_xml:
        return None
    from xml.etree import ElementTree as ET

    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return None
    ns = root.tag.split("}", 1)[0] + "}" if root.tag.startswith("{") else ""
    pixels = root.find(f".//{ns}Pixels")
    if pixels is None:
        return None
    try:
        size_c = int(pixels.attrib.get("SizeC", ""))
    except ValueError:
        return None
    return size_c if size_c > 0 else None

