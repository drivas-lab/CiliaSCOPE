"""Reader for Keyence BZ-X pixel-size and acquisition metadata.

Native BZ-X TIFFs carry no usable TIFF calibration tags (typically 96 DPI), so pixel
size (µm/px) is parsed from the UTF-8 ``<SingleFileProperty>`` XML block appended
after the image bytes.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision

# The Keyence-specific marker that discriminates a BZ-X metadata block
# from any other ``<?xml`` a file might contain. PEPITA-tools keys its
# parser on this element; it is the root of the property tree the
# vendor appends.
_KEYENCE_OPEN_MARKER = b"<SingleFileProperty"
_KEYENCE_CLOSE_MARKER = b"</SingleFileProperty>"

# How much of the end of a file is searched for the block before anything
# else is read. The BZ-X writes the block as the last bytes of the file. In
# 64 native BZ-X 40x overlay TIFFs from the lab's own acquisitions, every
# block is at most 8527 bytes long and its closing tag is followed only by
# the 9 bytes that close its ``<Data>`` envelope; 38 channel files split
# from such overlays carry no block, as the sibling reader expects. Over all
# 102 files this window finds exactly the block a search of the whole file
# finds. The closing tag therefore falls inside the window; a block longer
# than the window is still read whole (see ``_extract_keyence_block_from``).
_KEYENCE_TAIL_BYTES = 64 * 1024
# How much is read at a time when a block begins before the window.
_KEYENCE_BACKWARD_CHUNK_BYTES = 1024 * 1024

# Magnification is stored as an integer ×100 of the objective value:
# 400, 1000, 2000, 4000, 10000 → 4×, 10×, 20×, 40×, 100×.
_MAGNIFICATION_SCALE: float = 100.0


class KeyenceSidecarMalformed(Exception):
    """Raised when an appended Keyence ``<SingleFileProperty>`` block is truncated,
    invalid XML, missing required positive-integer fields, or anisotropic.
    """


@dataclass(frozen=True)
class KeyenceMetadataResult:
    """Parsed Keyence BZ-X metadata: X-axis ``calibration`` (µm/px, source
    ``keyence_xml``), ``encoding_precision``, and optional ``lens_name`` and
    ``magnification`` (stored ×100 integer divided by 100).
    """

    calibration: PixelSizeCalibration
    encoding_precision: SourceEncodingPrecision
    lens_name: str | None
    magnification: float | None


def _extract_keyence_block(image_path: Path) -> bytes | None:
    """Extract the appended ``<SingleFileProperty>...</SingleFileProperty>`` bytes from
    ``image_path``, or ``None`` if missing or empty.
    """

    if not image_path.is_file():
        return None
    with open(image_path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size == 0:
            return None
        return _extract_keyence_block_from(handle, size, image_path.name)


def _extract_keyence_block_from(
    handle: BinaryIO, size: int, image_name: str
) -> bytes | None:
    """Extract the appended Keyence XML block from an open binary file of ``size``
    bytes, or ``None``.

    Reads the last ``_KEYENCE_TAIL_BYTES`` first, scanning backward in chunks if the
    closing tag is present without an opening tag. Leaves ``handle`` at the last read
    position and raises ``KeyenceSidecarMalformed`` if an opening tag has no closing
    tag.
    """

    window_start = max(0, size - _KEYENCE_TAIL_BYTES)
    handle.seek(window_start)
    tail = handle.read(size - window_start)
    open_idx = tail.rfind(_KEYENCE_OPEN_MARKER)
    if open_idx != -1:
        close_idx = tail.find(_KEYENCE_CLOSE_MARKER, open_idx)
        if close_idx == -1:
            raise _cut_short(image_name)
        return tail[open_idx : close_idx + len(_KEYENCE_CLOSE_MARKER)]
    if window_start == 0 or tail.rfind(_KEYENCE_CLOSE_MARKER) == -1:
        return None
    # The block ends inside the window and starts before it. Its start is
    # the last opening marker before the window; a marker split across a
    # chunk boundary is caught by overlapping the chunks by its length.
    block_start = _last_open_marker_before(handle, window_start + len(_KEYENCE_OPEN_MARKER) - 1)
    if block_start is None:
        return None
    handle.seek(block_start)
    block = handle.read(size - block_start)
    close_idx = block.find(_KEYENCE_CLOSE_MARKER)
    if close_idx == -1:
        raise _cut_short(image_name)
    return block[: close_idx + len(_KEYENCE_CLOSE_MARKER)]


def _last_open_marker_before(handle: BinaryIO, end: int) -> int | None:
    """The offset of the last ``<SingleFileProperty`` ending at or before ``end``."""

    overlap = len(_KEYENCE_OPEN_MARKER) - 1
    chunk_end = end
    while chunk_end > 0:
        chunk_start = max(0, chunk_end - _KEYENCE_BACKWARD_CHUNK_BYTES)
        handle.seek(chunk_start)
        chunk = handle.read(chunk_end - chunk_start)
        found = chunk.rfind(_KEYENCE_OPEN_MARKER)
        if found != -1:
            return chunk_start + found
        if chunk_start == 0:
            return None
        chunk_end = chunk_start + overlap
    return None


def _cut_short(image_name: str) -> KeyenceSidecarMalformed:
    return KeyenceSidecarMalformed(
        f"The Keyence metadata block in {image_name} is cut "
        "short: it has a start and no end."
    )


def _parse_block(block: bytes, image_path: Path) -> ET.Element:
    try:
        return ET.fromstring(block.decode("utf-8"))
    except (ET.ParseError, UnicodeDecodeError) as err:
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} is not "
            "well-formed XML."
        ) from err


def _find_container(root: ET.Element, tag: str) -> ET.Element | None:
    """Return the first descendant element named ``tag`` (or ``root``)."""

    if root.tag == tag:
        return root
    return next(iter(root.iter(tag)), None)


# The two quantities the pixel size is derived from, as a sentence names them.
_KEYENCE_QUANTITY_WORDS: dict[str, str] = {
    "OriginalImageSize": "image size in pixels",
    "XyStageRegion": "field of view in nanometres",
}


def _axis_words(child_tag: str) -> str:
    """``Width`` and ``Height`` as a sentence names them."""

    return child_tag.lower()


def _require_positive_int(
    container: ET.Element | None,
    child_tag: str,
    *,
    container_name: str,
    image_path: Path,
) -> int:
    """Return a positive-integer child value or raise on any departure."""

    if container is None:
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} does not state "
            f"the {_KEYENCE_QUANTITY_WORDS[container_name]}."
        )
    child = container.find(child_tag)
    text = (child.text or "").strip() if child is not None else ""
    if not text:
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} does not state "
            f"the {_axis_words(child_tag)} of the "
            f"{_KEYENCE_QUANTITY_WORDS[container_name]}."
        )
    try:
        value = int(text)
    except ValueError as err:
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} states the "
            f"{_axis_words(child_tag)} of the "
            f"{_KEYENCE_QUANTITY_WORDS[container_name]} as {text}, which is "
            "not a whole number."
        ) from err
    if value <= 0:
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} states the "
            f"{_axis_words(child_tag)} of the "
            f"{_KEYENCE_QUANTITY_WORDS[container_name]} as {value}, which is "
            "not positive."
        )
    return value


def _axes_agree(
    x_fov_nm: int,
    x_pixel_count: int,
    y_fov_nm: int,
    y_pixel_count: int,
) -> bool:
    """Return whether Keyence X/Y axes agree within their ±0.5 nm quantization
    half-units.

    Evaluates ``2 * |x_fov * y_n - y_fov * x_n| <= x_n + y_n`` in exact integers so
    pairs on the boundary are never rejected by float rounding.
    """

    return (
        2 * abs(x_fov_nm * y_pixel_count - y_fov_nm * x_pixel_count)
        <= x_pixel_count + y_pixel_count
    )


def _parse_optional_int_scaled(
    root: ET.Element, tag: str, scale: float
) -> float | None:
    container = _find_container(root, tag)
    if container is None:
        return None
    text = (container.text or "").strip()
    if not text:
        return None
    try:
        return int(text) / scale
    except ValueError:
        return None


def _parse_optional_text(root: ET.Element, tag: str) -> str | None:
    container = _find_container(root, tag)
    if container is None:
        return None
    text = (container.text or "").strip()
    return text or None


def read_keyence_calibration_from_tiff(
    image_path: str | Path,
) -> KeyenceMetadataResult | None:
    """Read BZ-X calibration and lens data from appended XML. Divide field width (nm) by
    pixel count and 1000. Keep the X pitch in µm/px and widen its uncertainty to
    cover the X–Y difference. Return None for absent data. Malformed or anisotropic
    blocks raise KeyenceSidecarMalformed.
    """

    image_path = Path(image_path)
    block = _extract_keyence_block(image_path)
    if block is None:
        return None
    return _keyence_result_from_block(block, image_path)


def read_keyence_calibration_from_open_file(
    handle: BinaryIO, size: int, image_path: str | Path
) -> KeyenceMetadataResult | None:
    """Open-file form of :func:`read_keyence_calibration_from_tiff`. Leaves ``handle``
    at the end of its reads and raises ``KeyenceSidecarMalformed`` on malformed
    blocks.
    """

    if size == 0:
        return None
    image_path = Path(image_path)
    block = _extract_keyence_block_from(handle, size, image_path.name)
    if block is None:
        return None
    return _keyence_result_from_block(block, image_path)


def _keyence_result_from_block(block: bytes, image_path: Path) -> KeyenceMetadataResult:
    """Parse one extracted block; raise ``KeyenceSidecarMalformed`` if it cannot be."""

    root = _parse_block(block, image_path)

    original_size = _find_container(root, "OriginalImageSize")
    x_pixels = _require_positive_int(
        original_size, "Width", container_name="OriginalImageSize", image_path=image_path
    )
    y_pixels = _require_positive_int(
        original_size, "Height", container_name="OriginalImageSize", image_path=image_path
    )

    stage_region = _find_container(root, "XyStageRegion")
    x_fov_nm = _require_positive_int(
        stage_region, "Width", container_name="XyStageRegion", image_path=image_path
    )
    y_fov_nm = _require_positive_int(
        stage_region, "Height", container_name="XyStageRegion", image_path=image_path
    )

    x_um = x_fov_nm / x_pixels / 1000.0
    y_um = y_fov_nm / y_pixels / 1000.0

    if not _axes_agree(x_fov_nm, x_pixels, y_fov_nm, y_pixels):
        raise KeyenceSidecarMalformed(
            f"The Keyence metadata block in {image_path.name} states "
            f"{pixel_size_value_text(x_um)} µm/px across and "
            f"{pixel_size_value_text(y_um)} µm/px down, so its pixels are not "
            "square."
        )

    calibration = PixelSizeCalibration(
        pixel_size_um=x_um,
        source="keyence_xml",
    )
    # X is returned as the one pixel size; it is stated no more finely than
    # the distance at which Y was accepted.
    encoding_precision = SourceEncodingPrecision.from_keyence_fov_nm(
        x_pixels
    ).widened_to(abs(x_um - y_um))

    return KeyenceMetadataResult(
        calibration=calibration,
        encoding_precision=encoding_precision,
        lens_name=_parse_optional_text(root, "LensName"),
        magnification=_parse_optional_int_scaled(
            root, "Magnification", _MAGNIFICATION_SCALE
        ),
    )


__all__ = [
    "KeyenceMetadataResult",
    "KeyenceSidecarMalformed",
    "read_keyence_calibration_from_open_file",
    "read_keyence_calibration_from_tiff",
]
