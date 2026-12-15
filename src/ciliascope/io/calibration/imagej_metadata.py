"""The length unit ImageJ records in a TIFF's ImageDescription block.

ImageJ and Fiji state a spatial calibration in two places. The baseline
``XResolution`` and ``YResolution`` tags hold pixels per unit of length,
and the unit itself is a line of text, ``unit=...``, in the ImageDescription
block that starts with ``ImageJ=``. The ``ResolutionUnit`` tag cannot name
the unit: it has codes only for inch and centimetre, so ImageJ writes 1
(no absolute unit) for every other unit, micrometres included.

How ImageJ writes and reads the pair, in the ImageJ source (repository
``imagej/ImageJ`` at commit 4c4975d, whose ``ij/ImageJ.java`` sets
``VERSION = "1.54u"`` and ``BUILD = "8"``):

* ``ij/io/TiffEncoder.java``, ``writeIFD``: the resolution tags are
  written only for a calibrated image, with ``ResolutionUnit`` 2 for the
  unit ``inch``, 3 for ``cm`` and 1 for anything else. ``writeScale``
  writes each resolution as ``1 / pixel width`` in the image's unit.
* ``ij/io/FileSaver.java``, ``getDescriptionString``: the unit is written
  as ``unit=<text>``, with every character outside printable ASCII
  replaced by a ``\\uXXXX`` escape (``appendEscapedLine``), so the micro
  sign reaches the file as the six characters ``\\u00B5``.
* ``ij/measure/Calibration.java``, ``sanitizeUnit``: ImageJ turns the unit
  ``um`` into ``µm`` (micro sign, U+00B5) when it is set, so a file ImageJ
  saved states micrometres as ``\\u00B5m`` or as whatever else the user
  typed (``micron`` is the example its own documentation uses). An empty
  unit means ``pixel``, the uncalibrated default.
* ``ij/io/FileOpener.java``, ``decodeDescriptionString`` and
  ``setCalibration``: on reading, the unit is the ``unit`` property of the
  block and the pixel width is ``1 / XResolution`` in that unit, whatever
  ``ResolutionUnit`` says. The one exception is a file whose
  ``ResolutionUnit`` is centimetre and whose unit is exactly ``um``: the
  resolution is then taken as pixels per centimetre.
* ``ij/plugin/filter/ImageProperties.java``, ``getUnitIndex``: where ImageJ
  itself converts between length units it compares them in lower case.

ImageJ therefore never leaves ``ResolutionUnit`` at inch or centimetre
beside a unit of another length. A file that has both was re-saved by other
software, which kept the description block and wrote a resolution of its own
(a print density, usually). Its tags are one pixel size in the unit
``ResolutionUnit`` names and another in the unit the block names, and which
is meant cannot be told from the file, so it is read as stating no pixel
size: :class:`ciliascope.io.calibration.pixel_size_calibration.ResolutionTagsReadTwoWays`.

ImageJ accepts any text as a unit. Only the units named in
``IMAGEJ_UNIT_TO_UM`` are converted here; any other (``pixel``, an empty
unit, free text) is not a length this module can turn into micrometres.
A unit written out as a word (``Micron``, ``NANOMETER``) is matched in any
case, as ImageJ matches it. A unit symbol is matched as written, because
case carries meaning in a symbol: ``mm`` is a millimetre, and ``Mm`` or
``M`` is not.
"""

from __future__ import annotations

import re

from ciliascope.io.calibration.source_encoding_precision import _OME_UNIT_TO_UM

# Length units converted to micrometres. The micrometre, nanometre,
# millimetre and metre spellings are those accepted for OME-XML. Added to
# them are the Greek letter mu (U+03BC), which some writers use in place of
# the micro sign (U+00B5), and ImageJ's own names for the two units
# ``ResolutionUnit`` can express, ``cm`` and ``inch``
# (``ij/io/TiffDecoder.java``). One inch is 25400 um and one centimetre
# 10000 um, both exact.
IMAGEJ_UNIT_TO_UM: dict[str, float] = {
    **_OME_UNIT_TO_UM,
    "μm": 1.0,
    "cm": 1.0e4,
    "inch": 25400.0,
}

# The entries that are words; the rest are symbols.
_UNIT_WORDS: frozenset[str] = frozenset(
    unit for unit in IMAGEJ_UNIT_TO_UM if unit.isascii() and len(unit) >= 4
)

_JAVA_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def decode_imagej_unit(raw_unit: str) -> str:
    """The unit text as ImageJ reads it back from the description block.

    Parameters
    ----------
    raw_unit : str
        The ``unit`` value as tifffile returns it, i.e. as written.

    Returns
    -------
    str
        The text with each ``\\uXXXX`` escape replaced by its character
        and each doubled backslash by one, stripped of surrounding
        whitespace.

    Notes
    -----
    ImageJ reads the block as Java properties, which turns each
    ``\\uXXXX`` escape into its character. ImageJ writes a backslash itself
    as ``\\u005C``. A doubled backslash, which Java properties also read as
    one, is undone too, for a file from another writer.
    """

    decoded = _JAVA_UNICODE_ESCAPE_RE.sub(
        lambda match: chr(int(match.group(1), 16)), raw_unit
    )
    return decoded.replace("\\\\", "\\").strip()


def imagej_unit_to_um(raw_unit: object) -> float | None:
    """Micrometres in one of the given ImageJ units, or ``None``.

    Parameters
    ----------
    raw_unit : object
        The unit text as written in the description block; it is decoded
        with :func:`decode_imagej_unit` first.

    Returns
    -------
    float | None
        Micrometres per unit. A unit word is matched in any case, a unit
        symbol exactly as written. ``None`` when the value is not text or
        names no unit in ``IMAGEJ_UNIT_TO_UM``.
    """

    if not isinstance(raw_unit, str):
        return None
    unit = decode_imagej_unit(raw_unit)
    if unit.lower() in _UNIT_WORDS:
        return IMAGEJ_UNIT_TO_UM[unit.lower()]
    return IMAGEJ_UNIT_TO_UM.get(unit)


def imagej_axis_units(tif) -> tuple[str, str] | None:
    """The X and Y unit texts of an open TIFF's ImageJ block, as written.

    Parameters
    ----------
    tif
        An open ``tifffile.TiffFile``.

    Returns
    -------
    tuple[str, str] | None
        ``(unit, yunit)``, with ``yunit`` taken as ``unit`` when absent,
        because ImageJ writes one ``unit`` for both axes and a separate
        ``yunit`` only when the Y unit differs
        (``FileSaver.getDescriptionString``). ``None`` when the file has no
        readable ImageJ block or either unit is not text.
    """

    try:
        metadata = tif.imagej_metadata
    except ValueError:
        return None
    if not isinstance(metadata, dict):
        return None
    unit = metadata.get("unit")
    if not isinstance(unit, str):
        return None
    y_unit = metadata.get("yunit", unit)
    if not isinstance(y_unit, str):
        return None
    return unit, y_unit


def imagej_axis_units_to_um(tif) -> tuple[float, float] | None:
    """Micrometres per ImageJ unit for the X and Y axes of an open TIFF.

    Parameters
    ----------
    tif
        An open ``tifffile.TiffFile``.

    Returns
    -------
    tuple[float, float] | None
        ``(x_um_per_unit, y_um_per_unit)``. ``None`` when the file has no
        ImageJ block, the block names no unit, or either axis's unit is
        not one this module converts.
    """

    units = imagej_axis_units(tif)
    if units is None:
        return None
    x_factor = imagej_unit_to_um(units[0])
    y_factor = imagej_unit_to_um(units[1])
    if x_factor is None or y_factor is None:
        return None
    return x_factor, y_factor


__all__ = [
    "IMAGEJ_UNIT_TO_UM",
    "decode_imagej_unit",
    "imagej_axis_units",
    "imagej_axis_units_to_um",
    "imagej_unit_to_um",
]
