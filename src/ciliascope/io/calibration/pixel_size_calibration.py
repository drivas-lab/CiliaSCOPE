"""Pixel-size calibration readers and cross-source agreement logic.

Parses sample-plane pixel size from image metadata (OME-XML PhysicalSize,
baseline TIFF resolution tags, and the resolution ImageJ states through
its ImageDescription block), derives the per-source encoding precision,
and resolves a single calibration across multiple on-disk sources via the
three-tier agreement / warning / conflict dispatcher.

The OME and baseline unit tables, the anisotropy tolerances, and the
plausibility envelope live here alongside the readers that consume them.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NoReturn

import tifffile

from ciliascope.contracts.validators import require_positive_float
from ciliascope.io.calibration.imagej_metadata import (
    decode_imagej_unit,
    imagej_axis_units,
    imagej_axis_units_to_um,
)
from ciliascope.io.calibration.source_encoding_precision import (
    _OME_UNIT_TO_UM,
    SourceEncodingPrecision,
    agree_within_half_units,
    precision_rank,
    saturated_tiff_denominator,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_label,
    pixel_size_source_states,
    pixel_size_value_text,
)

# OME-XML PhysicalSize*Unit values accepted for conversion to µm/px, the
# single sample-package unit. The header-inspection reader in
# ``io/source/tiff_metadata.py`` reads OME pixel size through
# ``read_pixel_size_probe_from_ome_xml`` and so through the same table.
_ACCEPTED_OME_UNITS = frozenset(_OME_UNIT_TO_UM)

# ResolutionUnit = 2 -> inch; 1 inch == 25400 um.
# ResolutionUnit = 3 -> centimeter; 1 cm == 10000 um.
_BASELINE_UNIT_TO_UM = {2: 25400.0, 3: 10000.0}

# The accepted range of sample-plane pixel sizes, 0.01 to 10 um/px. Every
# route that takes a pixel size refuses a value outside it; baseline TIFF
# resolution tags are the main source of such values, because image
# writers fill them with a display or print density. Its basis, bound by
# bound:
#
# * Ceiling, 10 um/px. A print density of D dots per inch read as a pixel
#   size is 25400 / D um/px, so the ceiling sits at D = 25400 / 10 = 2540
#   dpi: the common screen, print and scanner densities (72, 96, 150, 300,
#   600, 1200, 2400 dpi give 352.8, 264.6, 169.3, 84.7, 42.3, 21.2,
#   10.6 um/px) land above it. Scanner densities of 2540 dpi and more
#   (4800 dpi reads as 5.29 um/px) land inside the range and are not
#   distinguished from a real pixel size.
#   On the sample side, at 10 um/px a nucleus (typically 10 to 30 um
#   across) spans one to three pixels and a cilium (1 to
#   5 um long) less than one, so no object this tool segments is resolved.
# * Floor, 0.01 um/px. The finest pixel a diffraction-limited image needs
#   is half its resolution (Nyquist). Abbe's lateral limit is
#   lambda / (2 NA); at 405 nm through an NA 1.49 objective, about the most
#   resolving combination in fluorescence use, that is 405 / 2.98 = 136 nm,
#   so the Nyquist pixel is 68 nm, about seven times the floor. A finer
#   pixel than the floor is not a diffraction-limited image: it is a
#   rendered super-resolution (localisation) image or an expanded sample
#   reported at its expanded scale, neither of which this range admits.
#
# The range is broader than the suggestion catalog ({0.05, 0.09, 0.20,
# 1.00} um/px, typical cilium imaging near 0.09) so that a typed value
# outside the catalog still passes. A value outside it is not malformed
# TIFF metadata; it is not a usable sample-plane calibration, so the
# caller goes on to ask a person for the pixel size.
_BASELINE_TIFF_MIN_PLAUSIBLE_UM_PER_PX = 0.01
_BASELINE_TIFF_MAX_PLAUSIBLE_UM_PER_PX = 10.0


def _baseline_tiff_pixel_size_is_plausible(value_um_per_px: float) -> bool:
    return (
        _BASELINE_TIFF_MIN_PLAUSIBLE_UM_PER_PX
        <= value_um_per_px
        <= _BASELINE_TIFF_MAX_PLAUSIBLE_UM_PER_PX
    )


# The same envelope under a public name, for an entry point that must
# refuse a pixel size no light-microscopy image has before it rescales an
# image by it.
PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX: tuple[float, float] = (
    _BASELINE_TIFF_MIN_PLAUSIBLE_UM_PER_PX,
    _BASELINE_TIFF_MAX_PLAUSIBLE_UM_PER_PX,
)


def pixel_size_is_plausible(value_um_per_px: float) -> bool:
    """Whether a pixel size lies inside the sample-plane admission envelope.

    Parameters
    ----------
    value_um_per_px : float
        The pixel size in µm/px.

    Returns
    -------
    bool
        True inside ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX``, bounds
        included: the envelope the baseline TIFF reader applies to
        resolution tags.
    """

    return _baseline_tiff_pixel_size_is_plausible(float(value_um_per_px))


def pixel_size_outside_accepted_range(
    value_um_per_px: float,
) -> str | None:
    """The statement that a pixel size is outside the accepted range, or ``None``.

    Parameters
    ----------
    value_um_per_px : float
        The pixel size in µm/px.

    Returns
    -------
    str | None
        ``None`` for a value inside ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX``.
        Otherwise the clause every refusal of such a value is built on, so
        that a typed value, a command-line value, a package about to be
        written and a stored package about to be measured are all refused
        in the same words: ``"5000 µm/px is outside the accepted 0.01 to 10
        µm/px"``. The caller says what the value belongs to and what to do
        about it.
    """

    value = float(value_um_per_px)
    if pixel_size_is_plausible(value):
        return None
    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    return f"{value:.6g} µm/px is outside the accepted {low:g} to {high:g} µm/px"


def recorded_pixel_size_outside_accepted_range(
    value_um_per_px: float, source: str
) -> str | None:
    """The statement that a stored sample's pixel size is outside the accepted range, or ``None``.

    Everything that takes a stored sample (measuring it, validating it,
    exporting it, taking it into a corpus) refuses such a sample with this
    clause, so the reason reads the same wherever the sample is turned
    away.

    Parameters
    ----------
    value_um_per_px : float
        The pixel size the sample records, in µm/px.
    source : str
        The pixel-size source the sample records.

    Returns
    -------
    str | None
        ``None`` inside the accepted range. Otherwise the clause of
        :func:`pixel_size_outside_accepted_range` followed by what the
        value is and where the sample says it came from, in words:
        ``"5000 µm/px is outside the accepted 0.01 to 10 µm/px (the pixel
        size the sample records, from a value entered by hand)"``.
    """

    statement = pixel_size_outside_accepted_range(value_um_per_px)
    if statement is None:
        return None
    return (
        f"{statement} (the pixel size the sample records, from "
        f"{pixel_size_source_label(source)})"
    )


# Relative bound on the X/Y pixel-size disagreement that every metadata
# reader (OME-XML, baseline TIFF, the header-inspection reader in
# ``io/source/tiff_metadata.py`` and the Leica sidecar reader) accepts as
# still-effectively-isotropic. A larger disagreement is treated as an
# anisotropic acquisition, which the single scalar ``pixel_size_um`` of a
# sample package cannot represent. The bound makes no claim about cause:
# one file cannot distinguish deliberate anisotropy, a per-axis difference
# in the instrument's calibration, and writer choice.
#
# Evidence. One Leica widefield instrument's compact-form sidecars record X
# and Y as separate ``Length`` and ``NumberOfElements`` pairs, a pixel size
# being ``Length / (NumberOfElements - 1)`` (the reason is beside the
# compact branch of ``leica_metadata._read_axis_unguarded``). On its 63x
# field, ``Length="2.218776e-04"`` m over 2432 elements for X and
# ``Length="1.853698e-04"`` m over 2032 for Y decode to X = 9.1270095e-02
# and Y = 9.1270212e-02 um/px, 1.283e-06 relative apart; fifteen more image
# geometries (slide overviews and their pyramid levels, 470 to 15596 pixels
# a side at 3.6 to 57.5 um/px) disagree by 0.98e-06 to 1.28e-06. The
# field's disagreement is 2.6 times what two roundings of one value could
# leave (~2e-08 um/px per axis), and the resolution tags the same software
# wrote differ between X and Y by 0.97e-06 to 1.30e-06, so it is in the
# vendor's own numbers rather than in their serialisation. Its cause is not
# known.
#
# Value. The largest observed disagreement, 1.283e-06, rounded up to the
# next power of ten, which leaves a margin of 7.8 times here (between 1 and
# 10 times by construction). The bound rests on one instrument (four
# slides, sixteen image geometries); an observation above 1e-5 would move
# it to the next decade up.
#
# ``_xy_axes_agree`` applies the bound together with the two axes' encoding
# half-units, for the baseline TIFF tags here and for the Leica sidecar
# reader. The OME check applies the relative bound alone: an OME writer
# may print a float in its shortest decimal form (``PhysicalSizeX="0.5"``
# for exactly 0.5), so the digit count does not bound how finely the value
# was known. Two axes that decode to the same number differ by zero, and
# the half-unit comparison already allows for float rounding at its
# boundary.
#
# The same constant separates a drift from a conflict when a Leica sidecar
# is compared with the image's own metadata (see
# ``discover_pixel_size_calibration``): it is the one measured size of the
# disagreement this vendor's software leaves between two statements of one
# pixel size.
_XY_ANISOTROPY_REL_TOL = 1e-5


def _xy_axes_agree(
    x_um_per_px: float,
    x_half_unit_um_per_px: float,
    y_um_per_px: float,
    y_half_unit_um_per_px: float,
) -> bool:
    """Whether X and Y pixel sizes are one isotropic value.

    The axes agree when either holds:

    * They differ by no more than the sum of the two axes' encoding
      half-units. Each axis was rounded on its own, so two encodings of
      one true value can differ by up to that sum. This is the term that
      matters for a coarse encoding: a resolution tag quantised by an
      integer denominator, where neighbouring values at a 0.09 um/px field
      are 2.6e-05 relative apart, or a three-decimal ``Voxel`` string.
    * They differ by no more than ``_XY_ANISOTROPY_REL_TOL`` times the
      mean of the two values, which covers the X/Y disagreement measured
      in finely encoded vendor records.

    A genuinely anisotropic acquisition differs by a tenth or more, far
    beyond both.
    """

    if agree_within_half_units(
        x_um_per_px, x_half_unit_um_per_px, y_um_per_px, y_half_unit_um_per_px
    ):
        return True
    mean_value = (x_um_per_px + y_um_per_px) * 0.5
    return abs(x_um_per_px - y_um_per_px) <= _XY_ANISOTROPY_REL_TOL * mean_value


@dataclass(frozen=True)
class PixelSizeCalibration:
    """Isotropic sample-plane pixel size parsed from image metadata.

    Attributes
    ----------
    pixel_size_um : float
        The pixel size in µm/px; must be a positive finite real.
    source : str
        One of the metadata sources in the type annotation.
    notice : str | None
        A sentence for the person when the value is not the one the source
        writes verbatim but one derived from it by a stated rule (an OME
        block whose axes carry the pixel-count divisor, source
        ``tiff_metadata_ome_pitch_corrected``); ``None`` otherwise.

    Raises
    ------
    ValueError
        For a pixel size that is not positive and finite, or an unknown
        source.
    TypeError
        For a pixel size that is not a real number.
    """

    pixel_size_um: float
    source: Literal[
        "tiff_metadata_ome",
        "tiff_metadata_ome_pitch_corrected",
        "tiff_metadata_baseline",
        "leica_xml",
        "keyence_xml",
        "imagej_metadata",
        "annotation_yaml",
        "sample_metadata_yaml",
    ]
    notice: str | None = None

    def __post_init__(self) -> None:
        require_positive_float(self.pixel_size_um, "pixel_size_um")
        if self.source not in {
            "tiff_metadata_ome",
            "tiff_metadata_ome_pitch_corrected",
            "tiff_metadata_baseline",
            "leica_xml",
            "keyence_xml",
            "imagej_metadata",
            "annotation_yaml",
            "sample_metadata_yaml",
        }:
            raise ValueError(f"unknown pixel-size source: {self.source!r}")


def read_pixel_size_calibration(
    path: str | Path,
) -> PixelSizeCalibration | None:
    """Return sample-plane pixel size parsed from image metadata.

    The pixel size ImageJ states, through resolution tags whose unit its
    ImageDescription block names, is read by
    :func:`read_imagej_pixel_size_probe` instead.

    Parameters
    ----------
    path : str | Path
        The image file.

    Returns
    -------
    PixelSizeCalibration | None
        The calibration of :func:`read_pixel_size_probe`. ``None`` when the
        file's name is not a TIFF's, or it carries no recognizable
        calibration within the accepted range in its OME block or in
        resolution tags with an absolute unit.

    Raises
    ------
    InputRefusal
        A ``ValueError`` worded for the person, on ill-formed calibration:
        anisotropic axes, unrecognized units, a resolution that is not a
        positive number, a resolution unit other than inch or centimetre,
        baseline TIFF with ResolutionUnit=1 and no ImageJ length unit, or
        OME-XML that tifffile reports is_ome=True for but that fails to
        parse as XML.
    UnreadableImageFile
        Also a ``ValueError``, for a file with a TIFF's name that cannot be
        opened as one.
    """
    probe = read_pixel_size_probe(path)
    return None if probe is None else probe[0]


class UnreadableImageFile(ValueError):
    """An image file whose metadata cannot be read at all.

    ``str()`` is the whole sentence, ``"<path> <reason>"``, which a caller
    may use as it stands or rebuild with the file named its own way, so the
    file is named once. It is a ``ValueError``, so a caller that refuses
    unreadable metadata refuses this too.

    Attributes
    ----------
    path : Path
        The file.
    reason : str
        Why, in plain words, as the predicate of a sentence whose subject
        is the file (``is not a TIFF file``, ``does not exist``, ``cannot
        be read``).
    """

    def __init__(self, path: str | Path, reason: str) -> None:
        self.path = Path(path)
        self.reason = reason
        super().__init__(f"{path} {reason}")


def open_tiff_for_metadata(path: str | Path) -> tifffile.TiffFile:
    """Open a TIFF to read its metadata, saying in plain words why it cannot be.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    tifffile.TiffFile
        The open file; the caller closes it.

    Raises
    ------
    UnreadableImageFile
        For a folder, and in place of the TIFF library's own error, which
        quotes the file's first bytes (``not a TIFF file:
        header=b'not '``), and of the operating system's, whose wording
        varies by platform and language (:func:`unreadable_image_file`).
    """

    # Windows refuses to open a folder with a permission error, not with
    # IsADirectoryError, so a folder is recognised before it is opened.
    if Path(path).is_dir():
        raise UnreadableImageFile(path, "is a folder, not an image file")
    try:
        return tifffile.TiffFile(str(path))
    except (tifffile.TiffFileError, OSError) as err:
        raise unreadable_image_file(path, err) from err


def unreadable_image_file(
    path: str | Path, err: tifffile.TiffFileError | OSError
) -> UnreadableImageFile:
    """The plain-words refusal for a TIFF that could not be opened, by cause.

    The one wording :func:`open_tiff_for_metadata` gives; a reader that
    opens the file itself words the failure the same way.

    Parameters
    ----------
    path : str | Path
        The file.
    err : tifffile.TiffFileError | OSError
        What opening it raised.

    Returns
    -------
    UnreadableImageFile
        Not raised: ``is not a TIFF file``, ``does not exist``, ``is a
        folder, not an image file``, ``cannot be opened: reading it is not
        permitted`` or ``cannot be read``, by the type of ``err``.
    """

    if isinstance(err, tifffile.TiffFileError):
        return UnreadableImageFile(path, "is not a TIFF file")
    if isinstance(err, FileNotFoundError):
        return UnreadableImageFile(path, "does not exist")
    if isinstance(err, IsADirectoryError):
        return UnreadableImageFile(path, "is a folder, not an image file")
    if isinstance(err, PermissionError):
        return UnreadableImageFile(path, "cannot be opened: reading it is not permitted")
    return UnreadableImageFile(path, "cannot be read")


def read_pixel_size_probe(
    path: str | Path,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """Path-level form of :func:`read_pixel_size_probe_from_tif`.

    Parameters
    ----------
    path : str | Path
        The image file.

    Returns
    -------
    tuple[PixelSizeCalibration, SourceEncodingPrecision] | None
        As :func:`read_pixel_size_probe_from_tif`; ``None`` also when the
        file's name is not a TIFF's.

    Raises
    ------
    UnreadableImageFile
        For a file with a TIFF's name that cannot be opened as one.
    InputRefusal
        As :func:`read_pixel_size_probe_from_tif`.
    """

    suffix = Path(path).suffix.lower()
    if suffix not in {".tif", ".tiff"}:
        return None
    with open_tiff_for_metadata(path) as tif:
        return read_pixel_size_probe_from_tif(tif)


def read_pixel_size_probe_from_tif(
    tif,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """Read calibration and its encoding precision from an open TIFF.

    Parameters
    ----------
    tif
        An open ``tifffile.TiffFile``.

    Returns
    -------
    tuple[PixelSizeCalibration, SourceEncodingPrecision] | None
        The pixel size with source ``tiff_metadata_ome``,
        ``tiff_metadata_ome_pitch_corrected`` or ``tiff_metadata_baseline``,
        and its precision. ``None`` when the OME block states a pixel size
        outside the accepted range (the tags are then not consulted), or
        states none and the tags state none inside it.

    Raises
    ------
    InputRefusal
        For ill-formed calibration in the OME block
        (:func:`read_pixel_size_probe_from_ome_xml`) or the baseline tags
        (a resolution that is not a positive number, no unit of length, a
        unit other than inch or centimetre, axes that are not square).

    Notes
    -----
    OME-XML ``PhysicalSize`` takes precedence over the baseline resolution
    tags. The precision is the half-unit of the on-disk encoding (a printed
    float for OME ``PhysicalSizeX``, rational numerator/denominator for the
    baseline tags), which the cross-source dispatcher uses as each probe's
    pair tolerance.

    A value outside ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX`` is not returned,
    from either place. The dispatcher sets such values aside for every
    source, but a loader that reads a file through this function alone
    never reaches the dispatcher, so the reader does not hand one out
    either. :func:`read_out_of_range_tiff_pixel_size` returns it to be
    reported.

    An OME block whose X and Y carry the pixel-count divisor signature
    (:func:`_divisor_corrected_ome_axes`) is returned corrected, with
    source ``tiff_metadata_ome_pitch_corrected`` and a ``notice`` that
    says so.
    """
    ome_xml = tif.ome_metadata
    if ome_xml:
        ome = _read_ome_pixel_size(ome_xml)
        if ome is not None and not pixel_size_is_plausible(ome.value_um):
            # The OME block states the pixel size; the baseline tags are
            # not consulted in its place.
            return None
        if ome is not None:
            return ome.calibration(), ome.precision
        # OME block present but no pixel-size record in it -> fall through.
    baseline = _read_pixel_size_probe_from_baseline_tags(tif)
    if baseline is not None:
        value, precision = baseline
        return (
            PixelSizeCalibration(
                pixel_size_um=value,
                source="tiff_metadata_baseline",
            ),
            precision,
        )
    return None


class OmeAnisotropicCalibration(InputRefusal):
    """Raised when OME-XML records non-isotropic X/Y physical pixel sizes.

    Its message says so in words for the person, with both stated sizes.
    """


@dataclass(frozen=True)
class _OmePixelSize:
    """The pixel size an OME block yields, and whether it was corrected.

    ``pitch_corrected`` is true when the block's X and Y carried the
    pixel-count divisor signature and ``value_um`` is the corrected X;
    ``notice`` then says so in words for the person.
    """

    value_um: float
    precision: SourceEncodingPrecision
    pitch_corrected: bool = False
    notice: str | None = None

    def calibration(self) -> PixelSizeCalibration:
        return PixelSizeCalibration(
            pixel_size_um=self.value_um,
            source=(
                "tiff_metadata_ome_pitch_corrected"
                if self.pitch_corrected
                else "tiff_metadata_ome"
            ),
            notice=self.notice,
        )


def read_pixel_size_probe_from_ome_xml(
    ome_xml: str,
) -> tuple[float, SourceEncodingPrecision] | None:
    """Read the pixel size in µm/px and its encoding precision from OME-XML.

    A multi-series OME-TIFF carries one ``<Pixels>`` element per series, and
    the series can differ in resolution (an overview, a pyramid level). The
    loader reads image data from the first series, so the pixel size is taken
    from the first ``<Pixels>`` element only; a later series' calibration never
    stands in for it. The header metadata reader
    (:mod:`ciliascope.io.source.tiff_metadata`) calls this function and
    :func:`read_pixel_size_probe_from_tif` reads the OME block by the same
    rules, so the value the load form displays is the value the loader
    measures with.

    Parameters
    ----------
    ome_xml : str
        The OME-XML text.

    Returns
    -------
    tuple[float, SourceEncodingPrecision] | None
        The X pixel size in µm/px and its precision, widened to the X-Y
        gap. ``None`` when the first ``<Pixels>`` element carries no
        ``PhysicalSizeX``, so an uncalibrated first series asks the user
        for a pixel size like any other uncalibrated file. X and Y that
        disagree with the pixel-count divisor signature are returned
        corrected (:func:`_divisor_corrected_ome_axes`). The value is
        returned whatever its size.

    Raises
    ------
    InputRefusal
        A ``ValueError``, for malformed XML, an unsupported unit, or a
        non-numeric value.
    OmeAnisotropicCalibration
        When X and Y disagree beyond the isotropy tolerance in any other
        way.
    """

    ome = _read_ome_pixel_size(ome_xml)
    return None if ome is None else (ome.value_um, ome.precision)


def _read_ome_pixel_size(ome_xml: str) -> _OmePixelSize | None:
    """:func:`read_pixel_size_probe_from_ome_xml`, saying whether the value was corrected."""

    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError as err:
        raise InputRefusal(
            "the OME metadata in the TIFF image description is not "
            "well-formed XML"
        ) from err

    pixels = next((elem for elem in root.iter() if elem.tag.endswith("Pixels")), None)
    if pixels is None or "PhysicalSizeX" not in pixels.attrib:
        return None

    # OME 2016-06 XSD declares PhysicalSizeXUnit default as µm
    # (U+00B5 + m); absence is therefore unambiguous.
    unit_x = pixels.attrib.get("PhysicalSizeXUnit", "µm").strip()
    unit_y = pixels.attrib.get("PhysicalSizeYUnit", unit_x).strip()
    x_scale = _OME_UNIT_TO_UM.get(unit_x)
    y_scale = _OME_UNIT_TO_UM.get(unit_y)
    if x_scale is None or y_scale is None:
        stated_units = unit_x if unit_x == unit_y else f"{unit_x} and {unit_y}"
        raise InputRefusal(
            f"the OME metadata states its pixel size in {stated_units}, a unit "
            "that cannot be converted to micrometres; the accepted units are "
            f"{', '.join(sorted(_ACCEPTED_OME_UNITS))}"
        )

    raw_x = pixels.attrib["PhysicalSizeX"]
    try:
        x_size = float(raw_x) * x_scale
    except ValueError as err:
        raise InputRefusal(
            f"the pixel width the OME metadata states, {raw_x}, is not a number"
        ) from err

    y_attr = pixels.attrib.get("PhysicalSizeY")
    if y_attr is not None:
        try:
            y_size = float(y_attr) * y_scale
        except ValueError as err:
            raise InputRefusal(
                f"the pixel height the OME metadata states, {y_attr}, is not a "
                "number"
            ) from err
        if abs(x_size - y_size) > _XY_ANISOTROPY_REL_TOL * (x_size + y_size) * 0.5:
            corrected = _divisor_corrected_ome_axes(pixels, x_size, y_size)
            if corrected is None:
                raise OmeAnisotropicCalibration(
                    _not_square("the OME metadata states", x_size, y_size)
                )
            # The width string is held to the same reading as an isotropic
            # block's, so an unreadable one is refused either way.
            _ome_width_precision(raw_x, unit_x)
            return corrected
        xy_gap = abs(x_size - y_size)
    else:
        xy_gap = 0.0
    precision = _ome_width_precision(raw_x, unit_x)
    # X is returned as the one pixel size; it is stated no more finely than
    # the distance at which Y was accepted.
    return _OmePixelSize(value_um=x_size, precision=precision.widened_to(xy_gap))


def _ome_width_precision(raw_x: str, unit_x: str) -> SourceEncodingPrecision:
    """The encoding precision of the OME ``PhysicalSizeX`` string, refused in words if unreadable."""

    try:
        return SourceEncodingPrecision.from_ome_xml_string(raw_x, unit=unit_x)
    except ValueError as err:
        raise InputRefusal(
            f"the pixel width the OME metadata states, {raw_x}, cannot be read "
            "as a decimal number"
        ) from err


def _divisor_corrected_ome_axes(
    pixels: ET.Element, x_size: float, y_size: float
) -> _OmePixelSize | None:
    """The pixel size of an OME block whose X and Y carry the pixel-count divisor.

    A Leica ``DimensionDescription`` gives each axis a ``Length`` from the
    centre of the first pixel to the centre of the last, which spans
    ``N - 1`` pixel pitches. Bio-Formats before version 5.3.3 divided it by
    the pixel count ``N`` on both X and Y (its documentation for the Leica
    LIF reader says so; the divisor changed to ``N - 1`` in Bio-Formats
    commit e8c0326, written by a Leica Microsystems developer), so an OME
    block it wrote states each axis low by ``(N - 1) / N`` of that axis's
    own count. The factor differs between the axes of a non-square image,
    and X, the longer axis on a wide field, reads the larger: on a 2432 by
    2032 field the divisor alone puts X above Y by
    (2431 * 2032) / (2432 * 2031) - 1 = 8.10e-05 relative.

    The true pitch of each axis is the stated value times ``N / (N - 1)``
    for its count, taken from the block's own ``SizeX`` and ``SizeY``. The
    block has the signature when the two corrected axes agree within a
    tolerance that is the sum of two terms:

    * The stated precision of the two OME values, carried through the
      correction. An OME ``PhysicalSize`` is a printed float, stated to
      half its float spacing
      (:meth:`SourceEncodingPrecision.from_ome_xml_string`); multiplied by
      ``N / (N - 1)`` that half-unit grows by the same factor.
    * The X/Y disagreement the acquisition software leaves in its own
      numbers once the right divisor is used: 0.98e-06 to 1.28e-06 relative
      over sixteen image geometries of one Leica instrument, bounded by
      ``_XY_ANISOTROPY_REL_TOL``. The derivation appears beside that constant.

    The relative term dominates, at 1e-05 of the mean against about 1e-16
    for the float precision. A block reaches this check only after its
    stated X and Y have failed the isotropy bound, that same 1e-05, so the
    values are inconsistent with one pixel size as written and consistent
    with one after the correction; on the 2432 by 2032 field the signature
    is eight times the tolerance. A square image has no signature here (both
    axes are low by the same factor and agree as written; a Leica sidecar
    beside it can still show the divisor, see
    :func:`square_ome_divisor_corrected_against_sidecar`), and neither has
    a block without both pixel counts: ``None`` is returned for these and
    for any disagreement the correction does not remove.

    The corrected X is the pixel size, stated no more finely than the
    distance between the corrected axes, with source
    ``tiff_metadata_ome_pitch_corrected`` and a notice for the person.
    """

    try:
        size_x = int(pixels.attrib["SizeX"])
        size_y = int(pixels.attrib["SizeY"])
    except (KeyError, ValueError):
        return None
    if size_x < 2 or size_y < 2 or size_x == size_y:
        return None
    x_factor = size_x / (size_x - 1)
    y_factor = size_y / (size_y - 1)
    x_corrected = x_size * x_factor
    y_corrected = y_size * y_factor
    x_half_unit = math.ulp(x_size) / 2.0 * x_factor
    y_half_unit = math.ulp(y_size) / 2.0 * y_factor
    gap = abs(x_corrected - y_corrected)
    mean_value = (x_corrected + y_corrected) * 0.5
    if gap > x_half_unit + y_half_unit + _XY_ANISOTROPY_REL_TOL * mean_value:
        return None
    precision = SourceEncodingPrecision(
        half_unit_absolute_um_per_px=x_half_unit,
        derivation="ome_xml_string",
        rounding_known=False,
    ).widened_to(gap)
    notice = (
        f"The OME metadata of this image states {pixel_size_value_text(x_size)} "
        f"µm/px across and {pixel_size_value_text(y_size)} µm/px down. They "
        "differ in the way some converters of Leica files, Bio-Formats "
        "before version 5.3.3 among them, wrote pixel sizes: each axis's "
        "length divided by its number of pixels "
        f"({size_x} across, {size_y} down) instead of by the number of "
        "steps between pixel centres, one fewer. Corrected for that, the "
        "two axes agree, and the corrected "
        f"{pixel_size_value_text(x_corrected)} µm/px is used."
    )
    return _OmePixelSize(
        value_um=x_corrected,
        precision=precision,
        pitch_corrected=True,
        notice=notice,
    )


def _sidecar_does_not_contradict(
    value_um: float, half_unit_um: float, sidecar_um: float, sidecar_half_unit_um: float
) -> bool:
    """Whether an in-file value and a Leica sidecar's stay inside the conflict bound.

    The bound :func:`discover_pixel_size_calibration` applies to the pair: the
    sum of their half-units, or ``_XY_ANISOTROPY_REL_TOL`` of their mean,
    whichever is larger.
    """

    gap = abs(value_um - sidecar_um)
    if gap <= half_unit_um + sidecar_half_unit_um:
        return True
    return gap <= _XY_ANISOTROPY_REL_TOL * (value_um + sidecar_um) * 0.5


def square_ome_divisor_corrected_against_sidecar(
    ome_xml: str,
    ome_probe: tuple[PixelSizeCalibration, SourceEncodingPrecision],
    sidecar_probe: tuple[PixelSizeCalibration, SourceEncodingPrecision],
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """The OME value of a square image corrected for the pixel-count divisor, when its sidecar shows it.

    The divisor :func:`_divisor_corrected_ome_axes` corrects (Bio-Formats
    before 5.3.3 dividing a Leica axis length by its pixel count ``N`` rather
    than ``N - 1``) leaves no signature in a square image: both axes are low
    by the same ``(N - 1) / N`` and agree as written. A Leica sidecar beside
    the image records the length and the count themselves, so it shows the
    divisor: the stated value is low against the sidecar by ``1 / N``
    relative (4.9e-04 on a 2048 by 2048 field, fifty times the
    ``_XY_ANISOTROPY_REL_TOL`` at which an in-file value and its sidecar
    conflict), and the stated value times ``N / (N - 1)`` agrees with it.

    Parameters
    ----------
    ome_xml : str
        The image's OME-XML text, for its ``SizeX`` and ``SizeY``.
    ome_probe : tuple[PixelSizeCalibration, SourceEncodingPrecision]
        The value read from that block and its precision.
    sidecar_probe : tuple[PixelSizeCalibration, SourceEncodingPrecision]
        The Leica sidecar's value and precision.

    Returns
    -------
    tuple[PixelSizeCalibration, SourceEncodingPrecision] | None
        The corrected value under source
        ``tiff_metadata_ome_pitch_corrected`` with a notice for the person,
        and its precision (the OME half-unit carried through the factor),
        when the OME value as stated contradicts the sidecar and the
        corrected value does not. ``None`` otherwise: for a probe that is
        not an uncorrected OME value, an OME block that does not parse, is
        not square or states no pixel counts, a stated value the sidecar
        already agrees with, and a gap the correction does not close (that
        one stays a conflict for the person to settle).
    """

    calibration, precision = ome_probe
    if calibration.source != "tiff_metadata_ome":
        return None
    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return None
    pixels = next((elem for elem in root.iter() if elem.tag.endswith("Pixels")), None)
    if pixels is None:
        return None
    try:
        size_x = int(pixels.attrib["SizeX"])
        size_y = int(pixels.attrib["SizeY"])
    except (KeyError, ValueError):
        return None
    if size_x != size_y or size_x < 2:
        return None
    sidecar, sidecar_precision = sidecar_probe
    stated = calibration.pixel_size_um
    half_unit = precision.half_unit_absolute_um_per_px
    sidecar_half_unit = sidecar_precision.half_unit_absolute_um_per_px
    if _sidecar_does_not_contradict(
        stated, half_unit, sidecar.pixel_size_um, sidecar_half_unit
    ):
        return None
    factor = size_x / (size_x - 1)
    corrected = stated * factor
    corrected_half_unit = half_unit * factor
    if not _sidecar_does_not_contradict(
        corrected, corrected_half_unit, sidecar.pixel_size_um, sidecar_half_unit
    ):
        return None
    notice = (
        f"The OME metadata of this image states {pixel_size_value_text(stated)} µm/px "
        f"and its Leica sidecar {pixel_size_value_text(sidecar.pixel_size_um)} µm/px. "
        "They differ in the way some converters of Leica files, Bio-Formats "
        "before version 5.3.3 among them, wrote pixel sizes: the length of the "
        f"image divided by its number of pixels ({size_x}) instead of by the "
        "number of steps between pixel centres, one fewer. Corrected for that, "
        "the two agree, and the corrected "
        f"{pixel_size_value_text(corrected)} µm/px is used."
    )
    return (
        PixelSizeCalibration(
            pixel_size_um=corrected,
            source="tiff_metadata_ome_pitch_corrected",
            notice=notice,
        ),
        SourceEncodingPrecision(
            half_unit_absolute_um_per_px=corrected_half_unit,
            derivation=precision.derivation,
            rounding_known=False,
        ),
    )


def _read_pixel_size_probe_from_baseline_tags(
    tif,
) -> tuple[float, SourceEncodingPrecision] | None:
    """The pixel size the baseline tags state, when it is a usable one.

    ``None`` when the tags state none, and also when what they state lies
    outside the admission envelope: that value is not a sample-plane
    calibration (a print density, or an ImageJ unit left at ``inch``). It
    is not dropped, though:
    :func:`read_out_of_range_tiff_pixel_size` returns it to be reported.
    """

    statement = _baseline_tags_statement(tif)
    if statement is None or not _baseline_tiff_pixel_size_is_plausible(statement[0]):
        return None
    return statement


def read_out_of_range_tiff_pixel_size(path: str | Path) -> PixelSizeCalibration | None:
    """The pixel size a TIFF states in OME-XML or baseline tags, when it is outside the envelope.

    OME-XML is read first, as in :func:`read_pixel_size_probe_from_tif`:
    when it states a pixel size the tags are not read.

    Parameters
    ----------
    path : str | Path
        The image file.

    Returns
    -------
    PixelSizeCalibration | None
        The value with source ``tiff_metadata_ome`` (or
        ``tiff_metadata_ome_pitch_corrected``) or ``tiff_metadata_baseline``,
        so that a caller can say what the file states and ask for the real
        pixel size. ``None`` for a file whose name is not a TIFF's, that
        states nothing in either place, or whose value is inside
        ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX``.

    Raises
    ------
    UnreadableImageFile
        For a file with a TIFF's name that cannot be opened as one.
    InputRefusal
        For ill-formed calibration, as :func:`read_pixel_size_probe_from_tif`.
    """

    if Path(path).suffix.lower() not in {".tif", ".tiff"}:
        return None
    with open_tiff_for_metadata(path) as tif:
        return read_out_of_range_tiff_pixel_size_from_tif(tif)


def read_out_of_range_tiff_pixel_size_from_tif(tif) -> PixelSizeCalibration | None:
    """Open-file form of :func:`read_out_of_range_tiff_pixel_size`."""

    ome_xml = tif.ome_metadata
    ome = _read_ome_pixel_size(ome_xml) if ome_xml else None
    if ome is not None:
        if pixel_size_is_plausible(ome.value_um):
            return None
        return ome.calibration()
    statement = _baseline_tags_statement(tif)
    if statement is None or _baseline_tiff_pixel_size_is_plausible(statement[0]):
        return None
    return PixelSizeCalibration(pixel_size_um=statement[0], source="tiff_metadata_baseline")


def _baseline_tags_statement(
    tif,
) -> tuple[float, SourceEncodingPrecision] | None:
    """What the baseline resolution tags state, whatever its size.

    ``None`` when they state nothing in a unit of their own: no tags,
    tifffile's default tags, a unit named only in the ImageJ block, or an
    absolute unit beside an ImageJ unit under which the same tags are
    another pixel size (:class:`ResolutionTagsReadTwoWays`).
    """

    first_page = tif.pages[0]
    tags = first_page.tags

    resolution_unit_tag = tags.get("ResolutionUnit")
    x_tag = tags.get("XResolution")
    y_tag = tags.get("YResolution")
    if x_tag is None or y_tag is None:
        return None

    x_res = _rational_to_float(x_tag.value, tag_name="XResolution")
    y_res = _rational_to_float(y_tag.value, tag_name="YResolution")
    if x_res <= 0 or y_res <= 0:
        raise InputRefusal(
            "the TIFF resolution tags state a resolution that is not positive "
            f"({x_res:g} and {y_res:g} pixels per unit)"
        )

    unit_code = int(resolution_unit_tag.value) if resolution_unit_tag is not None else 2
    # tifffile writes (XResolution=1, YResolution=1, ResolutionUnit=1) by default
    # when a caller supplies no resolution metadata; treat that sentinel pattern as
    # "no calibration" rather than an ill-formed file.
    if unit_code == 1 and x_res == 1.0 and y_res == 1.0:
        return None
    imagej = _imagej_units_for_tags(tif, unit_code)
    if unit_code == 1 and imagej is not None:
        # The unit is named in the ImageJ block. That statement is read by
        # ``read_imagej_pixel_size_probe_from_tif``; these tags alone give
        # no value.
        return None
    if imagej is not None and imagej.contradicts_tags:
        # The tags give another pixel size in the unit the ImageJ block
        # names. Neither reading is the file's one statement;
        # ``read_resolution_tags_read_two_ways_from_tif`` returns both.
        return None
    if unit_code == 1:
        raise InputRefusal(
            "the TIFF resolution tags state no unit of length, so no pixel "
            "size in micrometres follows from them"
        )
    if unit_code not in _BASELINE_UNIT_TO_UM:
        raise InputRefusal(
            f"the TIFF resolution unit is code {unit_code}, which is neither "
            "inch nor centimetre"
        )

    unit_to_um = _BASELINE_UNIT_TO_UM[unit_code]
    x_um_per_px = unit_to_um / x_res
    y_um_per_px = unit_to_um / y_res
    # Each axis's precision is that of its own rational; passing the decoded
    # value lets it be taken at the right scale for either resolution unit.
    x_precision = _baseline_rational_precision(x_tag.value, x_um_per_px)
    y_precision = _baseline_rational_precision(y_tag.value, y_um_per_px)
    if not (
        _saturated_tags_within_one_step(x_tag.value, y_tag.value)
        or _xy_axes_agree(
            x_um_per_px,
            x_precision.half_unit_absolute_um_per_px,
            y_um_per_px,
            y_precision.half_unit_absolute_um_per_px,
        )
    ):
        raise InputRefusal(
            _not_square("the TIFF resolution tags state", x_um_per_px, y_um_per_px)
        )
    # X is returned as the one pixel size; it is stated no more finely than
    # the distance at which Y was accepted.
    return x_um_per_px, x_precision.widened_to(abs(x_um_per_px - y_um_per_px))


# How a sentence names the unit of each absolute ``ResolutionUnit`` code.
_BASELINE_UNIT_WORDS = {2: "inch", 3: "centimetre"}


@dataclass(frozen=True)
class _ImageJUnitsForTags:
    """The units an ImageJ TIFF's resolution tags can be read in.

    ``units`` are the X and Y units the ImageJ block names, decoded, and
    ``um_per_unit`` the micrometres in one of each. ``tags_um_per_unit`` is
    the micrometres in the unit ``ResolutionUnit`` names, ``None`` when it
    names no absolute unit. ``same_statement`` is whether both readings of
    the tags give one pixel size: the two units are the same length
    (``ResolutionUnit`` inch with ``inch``, centimetre with ``cm``), or the
    pair is centimetre with ``um``, which ImageJ reads as pixels per
    centimetre (``ij/io/FileOpener.java``, ``decodeDescriptionString``).
    """

    units: tuple[str, str]
    um_per_unit: tuple[float, float]
    tags_um_per_unit: float | None
    same_statement: bool

    @property
    def contradicts_tags(self) -> bool:
        """Whether ``ResolutionUnit`` names an absolute unit the ImageJ unit differs from."""

        return self.tags_um_per_unit is not None and not self.same_statement


def _imagej_units_for_tags(tif, unit_code: int) -> _ImageJUnitsForTags | None:
    """The ImageJ block's units beside the ``ResolutionUnit`` code of an open TIFF.

    ``None`` when the file has no ImageJ block or the block names no length
    unit converted to micrometres.
    """

    um_per_unit = imagej_axis_units_to_um(tif)
    if um_per_unit is None:
        return None
    raw_units = imagej_axis_units(tif)
    assert raw_units is not None
    x_unit, y_unit = (decode_imagej_unit(unit) for unit in raw_units)
    tags_um_per_unit = _BASELINE_UNIT_TO_UM.get(unit_code)
    same_statement = tags_um_per_unit is not None and (
        tags_um_per_unit == um_per_unit[0] == um_per_unit[1]
        or (unit_code == 3 and x_unit == "um" and y_unit == "um")
    )
    return _ImageJUnitsForTags(
        units=(x_unit, y_unit),
        um_per_unit=um_per_unit,
        tags_um_per_unit=tags_um_per_unit,
        same_statement=same_statement,
    )


def _resolution_unit_code(tags) -> int:
    """The ``ResolutionUnit`` code of a page's tags; inch, the TIFF default, when absent."""

    resolution_unit_tag = tags.get("ResolutionUnit")
    return int(resolution_unit_tag.value) if resolution_unit_tag is not None else 2


@dataclass(frozen=True)
class ResolutionTagsReadTwoWays:
    """Resolution tags that give one pixel size in the TIFF's unit and another in ImageJ's.

    ``XResolution`` and ``YResolution`` are one statement, in pixels per
    unit of length. ImageJ writes ``ResolutionUnit`` inch only beside the
    unit ``inch`` and centimetre only beside ``cm``, and 1 (no absolute
    unit) beside every other unit, micrometres included
    (:mod:`ciliascope.io.calibration.imagej_metadata`). A file whose
    ``ResolutionUnit`` is inch or centimetre while its ImageJ block names a
    unit of another length was therefore not left this way by ImageJ:
    other software re-saved it, kept the description block and wrote its
    own resolution, typically a print density of 72 pixels per inch, which
    read as pixels per micron is 0.0139 µm/px and looks like a pixel size.
    Which of the two the tags mean cannot be told from the file, so neither
    reading is used and the image has no pixel size from its tags.

    Both values are of the first axis whose two units differ.

    Attributes
    ----------
    tags_unit : str
        The unit ``ResolutionUnit`` names, in words (``inch``,
        ``centimetre``).
    tags_um_per_px : float
        The pixel size in µm/px read in that unit.
    imagej_unit : str
        The unit the ImageJ block names, as written there (decoded).
    imagej_um_per_px : float
        The pixel size in µm/px read in that unit.
    """

    tags_unit: str
    tags_um_per_px: float
    imagej_unit: str
    imagej_um_per_px: float

    def sentence(self, file_name: str) -> str:
        """Both readings, and that neither was used, as one sentence naming the file."""

        return (
            f"The TIFF resolution tags of {file_name} give "
            f"{pixel_size_value_text(self.tags_um_per_px)} µm/px in the TIFF's "
            f"own unit ({self.tags_unit}) and "
            f"{pixel_size_value_text(self.imagej_um_per_px)} µm/px in the unit "
            f"its ImageJ metadata names ({self.imagej_unit}), so neither was used."
        )


def read_resolution_tags_read_two_ways(
    path: str | Path,
) -> ResolutionTagsReadTwoWays | None:
    """Path-level form of :func:`read_resolution_tags_read_two_ways_from_tif`.

    Returns ``None`` also when the file's name is not a TIFF's, and raises
    :class:`UnreadableImageFile` for a file with a TIFF's name that cannot
    be opened as one.
    """

    if Path(path).suffix.lower() not in {".tif", ".tiff"}:
        return None
    with open_tiff_for_metadata(path) as tif:
        return read_resolution_tags_read_two_ways_from_tif(tif)


def read_resolution_tags_read_two_ways_from_tif(tif) -> ResolutionTagsReadTwoWays | None:
    """The two pixel sizes an open TIFF's resolution tags give, when they give two.

    They give two when ``ResolutionUnit`` names an absolute unit (inch,
    which is also the TIFF default when the tag is absent, or centimetre)
    and the file's ImageJ block names a unit under which the same tags are
    another pixel size (:class:`ResolutionTagsReadTwoWays`). For such a
    file :func:`read_pixel_size_probe_from_tif`,
    :func:`read_out_of_range_tiff_pixel_size_from_tif` and
    :func:`read_imagej_pixel_size_probe_from_tif` all return ``None``, and
    this is what reports it.

    ``None`` for every other file: no ImageJ block or no convertible unit
    in it, no resolution tags, a ``ResolutionUnit`` that names no absolute
    unit, or two units under which the tags are the same pixel size. Also
    ``None`` for a resolution tag that is not a positive number; the value
    readers refuse such a tag in their own words.
    """

    tags = tif.pages[0].tags
    x_tag = tags.get("XResolution")
    y_tag = tags.get("YResolution")
    if x_tag is None or y_tag is None:
        return None
    unit_code = _resolution_unit_code(tags)
    imagej = _imagej_units_for_tags(tif, unit_code)
    if imagej is None or not imagej.contradicts_tags:
        return None
    assert imagej.tags_um_per_unit is not None
    axis = 0 if imagej.um_per_unit[0] != imagej.tags_um_per_unit else 1
    tag = (x_tag, y_tag)[axis]
    try:
        resolution = _rational_to_float(
            tag.value, tag_name=("XResolution", "YResolution")[axis]
        )
    except InputRefusal:
        return None
    if resolution <= 0:
        return None
    unit_per_px = _unit_per_pixel(tag.value, resolution)
    return ResolutionTagsReadTwoWays(
        tags_unit=_BASELINE_UNIT_WORDS[unit_code],
        tags_um_per_px=unit_per_px * imagej.tags_um_per_unit,
        imagej_unit=imagej.units[axis],
        imagej_um_per_px=unit_per_px * imagej.um_per_unit[axis],
    )


def read_imagej_pixel_size_probe(
    path: str | Path,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """Path-level form of :func:`read_imagej_pixel_size_probe_from_tif`.

    Returns ``None`` also when the file's name is not a TIFF's, and raises
    :class:`UnreadableImageFile` for a file with a TIFF's name that cannot
    be opened as one.
    """

    suffix = Path(path).suffix.lower()
    if suffix not in {".tif", ".tiff"}:
        return None
    with open_tiff_for_metadata(path) as tif:
        return read_imagej_pixel_size_probe_from_tif(tif)


def read_imagej_pixel_size_probe_from_tif(
    tif,
) -> tuple[PixelSizeCalibration, SourceEncodingPrecision] | None:
    """Read the pixel size ImageJ states in an open TIFF.

    Parameters
    ----------
    tif
        An open ``tifffile.TiffFile``.

    Returns
    -------
    tuple[PixelSizeCalibration, SourceEncodingPrecision] | None
        The X pixel size in µm/px with source ``imagej_metadata``, and its
        precision widened to the X-Y gap; ``None`` in the cases listed in
        the Notes.

    Raises
    ------
    InputRefusal
        A ``ValueError``, for a resolution that is not a positive number
        (a zero denominator included) and for X and Y pixel sizes that
        differ beyond the isotropy rule the baseline tags are held to.

    Notes
    -----
    ImageJ writes ``XResolution`` and ``YResolution`` as pixels per unit of
    length and names the unit in its ImageDescription block
    (:mod:`ciliascope.io.calibration.imagej_metadata` cites the ImageJ
    source for each step). The pixel size is the unit's size in
    micrometres divided by the resolution, as ImageJ itself computes it
    when it opens the file. The returned calibration has source
    ``imagej_metadata``. It is one of the readings of the image file:
    :func:`ciliascope.io.calibration.pixel_size_probes.collect_file_pixel_size_probes`
    collects it beside the OME block or the resolution tags read in their
    own unit, and :func:`discover_pixel_size_calibration` resolves and
    compares it as it does those.

    Returns ``None`` when:

    * the file has no ImageJ block, or the block names no unit, or a unit
      that is not a length converted here (``pixel``, free text);
    * the resolution tags are absent (ImageJ writes none for an
      uncalibrated image);
    * the tags already say the same thing with an absolute unit
      (``ResolutionUnit`` inch with the unit ``inch``, centimetre with
      ``cm``, or centimetre with ``um``, which ImageJ reads as pixels per
      centimetre) and the baseline reader returns that value, so this
      would be a second reading of one statement. When the baseline reader
      does not return it, because it lies outside the admission envelope,
      it is returned here, so that a calibration ImageJ wrote is reported
      and not lost between the two readers;
    * ``ResolutionUnit`` names an absolute unit (inch or centimetre) and
      the ImageJ block a unit under which the same tags are another pixel
      size. The tags are one statement, and a file that gives two readings
      of it states no usable pixel size by either; ImageJ does not write
      such a file (:class:`ResolutionTagsReadTwoWays`).
      :func:`read_resolution_tags_read_two_ways_from_tif` returns both
      readings to be reported;
    * the tags are tifffile's default ``1/1`` with ``ResolutionUnit`` 1.

    The value is returned whatever its size. A caller checks it against
    ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX`` before it is used
    (:func:`ciliascope.io.calibration.pixel_size_probes.collect_file_pixel_size_probes`
    does): a unit of ``inch`` on an image calibrated in micrometres gives
    thousands of micrometres per pixel, which is reported and not used.
    """

    tags = tif.pages[0].tags
    unit_code = _resolution_unit_code(tags)
    imagej = _imagej_units_for_tags(tif, unit_code)
    if imagej is None:
        return None
    x_tag = tags.get("XResolution")
    y_tag = tags.get("YResolution")
    if x_tag is None or y_tag is None:
        return None

    factors = imagej.um_per_unit
    same_statement_as_tags = imagej.same_statement
    if same_statement_as_tags:
        # Read as the tags' own unit says: pixels per inch or per centimetre.
        assert imagej.tags_um_per_unit is not None
        factors = (imagej.tags_um_per_unit, imagej.tags_um_per_unit)
    if unit_code == 1 and x_tag.value == (1, 1) and y_tag.value == (1, 1):
        # tifffile's default tags for a file written with no resolution,
        # which the baseline reader also takes as "no calibration". A
        # script that names a unit and gives no resolution has not stated
        # one micrometre per pixel. ImageJ itself writes that calibration
        # as 1000000/1000000, which is read below.
        return None

    x_res = _rational_to_float(x_tag.value, tag_name="XResolution")
    y_res = _rational_to_float(y_tag.value, tag_name="YResolution")
    if x_res <= 0 or y_res <= 0:
        raise InputRefusal(
            "the TIFF resolution tags the ImageJ metadata calibrates state a "
            f"resolution that is not positive ({x_res:g} and {y_res:g} pixels "
            "per unit)"
        )
    if imagej.contradicts_tags:
        # ``ResolutionUnit`` names an absolute unit under which the same
        # tags are another pixel size, so the ImageJ unit is one of two
        # readings and not the file's statement.
        return None
    x_um_per_px = _unit_per_pixel(x_tag.value, x_res) * factors[0]
    y_um_per_px = _unit_per_pixel(y_tag.value, y_res) * factors[1]
    x_precision = _imagej_rational_precision(x_tag.value, x_um_per_px)
    y_precision = _imagej_rational_precision(y_tag.value, y_um_per_px)
    if not _xy_axes_agree(
        x_um_per_px,
        x_precision.half_unit_absolute_um_per_px,
        y_um_per_px,
        y_precision.half_unit_absolute_um_per_px,
    ):
        raise InputRefusal(
            _not_square("the ImageJ metadata states", x_um_per_px, y_um_per_px)
        )
    if same_statement_as_tags and _baseline_tiff_pixel_size_is_plausible(x_um_per_px):
        # The baseline reader returns this value; one statement, read once.
        return None
    # X is returned as the one pixel size; it is stated no more finely than
    # the distance at which Y was accepted.
    return (
        PixelSizeCalibration(pixel_size_um=x_um_per_px, source="imagej_metadata"),
        x_precision.widened_to(abs(x_um_per_px - y_um_per_px)),
    )


def _unit_per_pixel(tag_value, resolution: float) -> float:
    """Length per pixel, in the tag's unit, for a pixels-per-unit tag.

    A rational pair is inverted in one division, denominator over
    numerator, so a tag such as ``10000/913`` decodes to the float
    nearest 0.0913 and not to the neighbour that dividing twice gives.
    """
    if isinstance(tag_value, tuple) and len(tag_value) == 2:
        return float(tag_value[1]) / float(tag_value[0])
    return 1.0 / resolution


def _imagej_rational_precision(
    tag_value, decoded_um_per_px: float
) -> SourceEncodingPrecision:
    """Encoding precision of one resolution tag read through the ImageJ block.

    A bare number in place of the rational pair is taken at face value,
    as :func:`_baseline_rational_precision` takes it.
    """
    if isinstance(tag_value, tuple) and len(tag_value) == 2:
        return SourceEncodingPrecision.from_imagej_rational(
            int(tag_value[0]),
            int(tag_value[1]),
            decoded_value_um_per_px=decoded_um_per_px,
        )
    return _baseline_rational_precision(tag_value, decoded_um_per_px)


def _saturated_tags_within_one_step(x_tag_value, y_tag_value) -> bool:
    """Whether two saturated-numerator tags are at most one denominator apart.

    Two such tags one denominator step apart differ by exactly the sum of
    their half-units, the largest gap two roundings of one resolution can
    leave. The comparison is made on the integer denominators, where it is
    exact; the same test on the decoded floats lands a few units in the
    last place either side of the bound and refuses some such pairs
    (denominators 39002 and 39003, for one).
    """

    pairs = []
    for value in (x_tag_value, y_tag_value):
        if not (isinstance(value, tuple) and len(value) == 2):
            return False
        pairs.append(saturated_tiff_denominator(int(value[0]), int(value[1])))
    x_denominator, y_denominator = pairs
    if x_denominator is None or y_denominator is None:
        return False
    return abs(x_denominator - y_denominator) <= 1


def _baseline_rational_precision(
    tag_value, decoded_um_per_px: float
) -> SourceEncodingPrecision:
    """Encoding precision of one baseline resolution tag.

    A bare number in place of the rational pair (seen from some older
    tifffile builds) has no integer pair to inspect, so it is taken at
    face value: half the float64 quantum of the decoded pixel size.
    """
    if isinstance(tag_value, tuple) and len(tag_value) == 2:
        return SourceEncodingPrecision.from_tiff_rational(
            int(tag_value[0]),
            int(tag_value[1]),
            decoded_value_um_per_px=decoded_um_per_px,
        )
    return SourceEncodingPrecision(
        half_unit_absolute_um_per_px=math.ulp(decoded_um_per_px) / 2.0,
        derivation="tiff_rational",
        rounding_known=False,
    )


# How the two resolution tags are named in a sentence.
_RESOLUTION_TAG_WORDS: dict[str, str] = {
    "XResolution": "horizontal resolution",
    "YResolution": "vertical resolution",
}


def _rational_to_float(value, *, tag_name: str) -> float:
    words = _RESOLUTION_TAG_WORDS.get(tag_name, tag_name)
    if isinstance(value, tuple) and len(value) == 2:
        numerator, denominator = value
        if denominator == 0:
            raise InputRefusal(
                f"the TIFF {words} tag is a fraction with a zero denominator"
            )
        return float(numerator) / float(denominator)
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise InputRefusal(f"the TIFF {words} tag is not a number") from err


def _not_square(subject: str, x_um_per_px: float, y_um_per_px: float) -> str:
    """The clause refusing a pixel size whose two axes differ.

    ``subject`` names the source with its verb (``the ImageJ metadata
    states``); the values are shown as every pixel size is, to six
    significant digits.
    """

    return (
        f"{subject} {pixel_size_value_text(x_um_per_px)} µm/px across and "
        f"{pixel_size_value_text(y_um_per_px)} µm/px down, so its pixels are "
        "not square"
    )


_ProbeVerdict = Literal["agreement", "warning", "no_value"]

# Sources read from inside the image file itself.
_IN_FILE_SOURCES: frozenset[str] = frozenset(
    {
        "tiff_metadata_ome",
        "tiff_metadata_ome_pitch_corrected",
        "tiff_metadata_baseline",
        "imagej_metadata",
        "keyence_xml",
    }
)

# Sources read from a separate file that is paired with the image by its
# filename stem in a neighbouring folder.
_NAME_MATCHED_SIDECAR_SOURCES: frozenset[str] = frozenset({"leica_xml"})

# Sources the acquisition software wrote from the instrument's own
# calibration: an OME block, a Keyence block, a Leica sidecar. The scale in
# an ImageJ block is not one of them. It is whatever Fiji held when the
# file was saved: a number typed into Set Scale, one carried over from
# another image by the Global box, or one left by a resize. The baseline
# resolution tags are not one either; image writers fill them with a
# display or print density as readily as with a calibration.
_ACQUISITION_WRITTEN_SOURCES: frozenset[str] = frozenset(
    {
        "tiff_metadata_ome",
        "tiff_metadata_ome_pitch_corrected",
        "keyence_xml",
        "leica_xml",
    }
)

# Sources that state a pixel size for one image in particular: its own
# metadata and the acquisition sidecar written for it.
_IMAGE_STATED_SOURCES: frozenset[str] = _IN_FILE_SOURCES | _NAME_MATCHED_SIDECAR_SOURCES

# The same sources under a public name: the ones whose value a person may
# choose for an image, in the plugin or with ``--confirm-pixel-size``.
IMAGE_STATED_PIXEL_SIZE_SOURCES: frozenset[str] = _IMAGE_STATED_SOURCES

# Records kept beside the images that state a pixel size for an image
# without being part of it: the ``sample_metadata.yaml`` that states one for
# every image in its folder, and the ``annotation.yaml`` delivered with an
# annotated sample. Each is named in a conflict with these words.
_KEPT_RECORD_STATEMENTS: dict[str, str] = {
    "sample_metadata_yaml": "The sample_metadata.yaml beside {image} states",
    "annotation_yaml": "The annotation.yaml delivered with {image} states",
}
_KEPT_RECORD_SCOPES: dict[str, str] = {
    "sample_metadata_yaml": " for every image in its folder",
    "annotation_yaml": "",
}
_KEPT_RECORD_SOURCES: frozenset[str] = frozenset(_KEPT_RECORD_STATEMENTS)

# Sources ordered by how closely each is tied to the image: the image file's
# own metadata, then the acquisition sidecar matched to it by name, then the
# hand-maintained records kept beside it. The order settles a choice between
# sources whose precisions cannot be compared, and makes the result
# independent of the order the probes are passed in.
_SOURCE_PROXIMITY: tuple[str, ...] = (
    "tiff_metadata_ome",
    "tiff_metadata_ome_pitch_corrected",
    "tiff_metadata_baseline",
    "imagej_metadata",
    "keyence_xml",
    "leica_xml",
    "annotation_yaml",
    "sample_metadata_yaml",
)


def _proximity(source: str) -> int:
    if source in _SOURCE_PROXIMITY:
        return _SOURCE_PROXIMITY.index(source)
    return len(_SOURCE_PROXIMITY)


@dataclass(frozen=True)
class PixelSizeProbeResult:
    """Outcome of the three-tier cross-source pixel-size dispatcher.

    The dispatcher (:func:`discover_pixel_size_calibration`) inspects every
    probe, one per applicable source (OME-XML, baseline resolution tags,
    ImageJ metadata, Keyence block, Leica sidecar, ``annotation.yaml``,
    ``sample_metadata.yaml``), and returns one of three verdicts:

    * ``"no_value"``: no probe returned a calibration. ``resolved``
      is ``None`` and the loader's suggestion-dropdown fallback fires.
    * ``"agreement"``: every pair of probes agrees, that is, differs by
      no more than the sum of the pair's half-units. The others are
      recorded on ``cross_checked_sources`` as agreement evidence.
    * ``"warning"``: at least one pair disagrees and the resolution rule
      still singles out one source among the disagreeing ones.

    A fourth outcome, conflict, raises a ``CiliaScopeError`` with stable
    code ``PIXEL_SIZE_CONFLICT`` rather than returning. When each verdict
    is reached and which source is resolved are in the Notes of
    :func:`discover_pixel_size_calibration`.

    Attributes
    ----------
    calibrations : tuple[PixelSizeCalibration, ...]
        The input probe values inside the accepted range, in call order,
        so a caller can inspect every value the dispatcher saw, not only
        the resolved pick.
    encoding_precisions : tuple[SourceEncodingPrecision, ...]
        Their precisions, in the same order.
    verdict : _ProbeVerdict
        ``"agreement"``, ``"warning"`` or ``"no_value"``.
    resolved : PixelSizeCalibration | None
        The resolved value; ``None`` for ``"no_value"``.
    cross_checked_sources : tuple[str, ...]
        The sources of every other probe, sorted alphabetically.
    tolerance_absolute_um_per_px : float
        The loosest probe half-unit in the set (single probe: that probe's
        own half-unit; 0.0 with no probes). It is informational
        provenance, not a single decision threshold; the tolerance actually
        applied is ``precision_a + precision_b`` for every pair (a, b).
    drift_warning_absolute_um_per_px : float | None
        For ``"warning"``, the largest gap in µm/px between the resolved
        value and any other probe; ``None`` otherwise.
    sidecar_problems : tuple[str, ...]
        Plain sentences naming every statement that was found and not
        used: an acquisition sidecar beside the image that could not be
        parsed, whose own values contradict each other, or whose pixel
        counts are not those of the image; resolution tags that give one
        pixel size in the TIFF's unit and another in the unit an ImageJ
        block names (:class:`ResolutionTagsReadTwoWays`); and values set
        aside as outside the accepted range. A sidecar's problem is
        reported here instead of failing the read whenever another source
        supplies the calibration.
    out_of_range : PixelSizeCalibration | None
        A pixel size one of the sources states that lies outside
        ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX``, the one most closely tied
        to the image; its ``source`` says which (any source: OME-XML,
        baseline tags, ImageJ metadata, a Keyence block, a Leica sidecar,
        ``annotation.yaml``, ``sample_metadata.yaml``). Such a value is not
        used and takes no part in the verdict: it is reported so that a
        surface can say what was stated, that it cannot be a sample-plane
        pixel size, and ask for the real one.
    notices : tuple[str, ...]
        Sentences a person reads about how the resolved value was
        obtained, when it is not the value its source writes verbatim (an
        OME block corrected for the pixel-count divisor).
    cross_checked_stated_um_per_px : dict[str, float]
        The value each cross-checked source states, keyed by source.
    """

    calibrations: tuple[PixelSizeCalibration, ...]
    encoding_precisions: tuple[SourceEncodingPrecision, ...]
    verdict: _ProbeVerdict
    resolved: PixelSizeCalibration | None
    cross_checked_sources: tuple[str, ...]
    tolerance_absolute_um_per_px: float
    drift_warning_absolute_um_per_px: float | None
    sidecar_problems: tuple[str, ...] = ()
    out_of_range: PixelSizeCalibration | None = None

    @property
    def notices(self) -> tuple[str, ...]:
        """What a person is told about how the resolved value was obtained."""

        if self.resolved is None or self.resolved.notice is None:
            return ()
        return (self.resolved.notice,)

    @property
    def cross_checked_stated_um_per_px(self) -> dict[str, float]:
        """The value each cross-checked source states, keyed by source, as read."""

        stated = {
            calibration.source: float(calibration.pixel_size_um)
            for calibration in self.calibrations
        }
        return {
            source: stated[source]
            for source in self.cross_checked_sources
            if source in stated
        }


def raise_pixel_size_conflict(
    *,
    image_path: Path | None,
    calibrations: Sequence[PixelSizeCalibration],
    tolerance_absolute_um_per_px: float,
    reason: str | None = None,
    suggested_source: str | None = None,
) -> NoReturn:
    """Raise a typed :class:`CiliaScopeError` for the conflict verdict.

    The conflict tier fires when the sources disagree and nothing
    principled picks one, so the dispatcher refuses rather than choosing.
    The CLI surface emits ``code: pixel_size_conflict`` with the listed
    calibrations and the pair tolerance in ``context``; the napari surface
    catches the same exception and opens the conflict-resolution dialog.

    Parameters
    ----------
    image_path : Path | None
        The image, named by its file name in the message; the context keeps
        the whole path. ``None`` when the dispatcher is called without a
        backing file (e.g. fabricated probes during testing).
    calibrations : Sequence[PixelSizeCalibration]
        Listed in the order given; a caller that has a value to propose as
        the default places it first.
    tolerance_absolute_um_per_px : float
        Carried in the context.
    reason : str | None
        Replaces the default statement of what disagrees (two sources that
        nothing ranks apart): one full sentence that names the values it is
        about.
    suggested_source : str | None
        The source of the proposed value, carried in the context.

    Raises
    ------
    CiliaScopeError
        Always, with code ``PIXEL_SIZE_CONFLICT``. The message is the
        statement followed by what to do: confirm the suggested value or
        choose another, or, with nothing suggested, choose the right one.
        The statement alone is carried in the context as ``statement``, for
        a surface that says in its own words how a choice is made there
        (the folder planner names the command-line argument).
    """

    if reason is None:
        statement = (
            f"The pixel-size sources of {conflict_image_words(image_path)} "
            "disagree by more than their rounding, and nothing ranks one "
            f"above another: {stated_values_text(calibrations)}."
        )
    else:
        statement = reason
    if suggested_source is None:
        remedy = "Choose the value that is right for this image."
    else:
        remedy = "Confirm the image's own value or choose another."
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT,
        message=f"{statement} {remedy}",
        context={
            "image_path": None if image_path is None else str(image_path),
            "statement": statement,
            "tolerance_absolute_um_per_px": tolerance_absolute_um_per_px,
            "suggested_source": suggested_source,
            "calibrations": [
                {"source": cal.source, "pixel_size_um": cal.pixel_size_um}
                for cal in calibrations
            ],
        },
    )


def conflict_image_words(image_path: Path | str | None) -> str:
    """The image a pixel-size conflict is about, as a sentence names it.

    Parameters
    ----------
    image_path : Path | str | None
        The image.

    Returns
    -------
    str
        Its file name, which is how a person finds it in the folder they
        gave; ``this image`` when there is no file behind the values.
    """

    return "this image" if image_path is None else Path(image_path).name


def stated_values_text(calibrations: Sequence[PixelSizeCalibration]) -> str:
    """What each source states, as one list in a sentence.

    Parameters
    ----------
    calibrations : Sequence[PixelSizeCalibration]
        The values, in the order they are named.

    Returns
    -------
    str
        ``OME-TIFF metadata states 0.0913 µm/px and TIFF resolution tags
        state 0.0645 µm/px``; three or more are separated by commas with
        ``and`` before the last. Values are shown to six significant
        digits.
    """

    stated = [
        f"{pixel_size_source_states(cal.source)} "
        f"{pixel_size_value_text(cal.pixel_size_um)} µm/px"
        for cal in calibrations
    ]
    if len(stated) <= 2:
        return " and ".join(stated)
    return ", ".join(stated[:-1]) + f", and {stated[-1]}"


def discover_pixel_size_calibration(
    probes: Sequence[tuple[PixelSizeCalibration, SourceEncodingPrecision]],
    *,
    image_path: Path | None = None,
    sidecar_problems: Sequence[str] = (),
    out_of_range: PixelSizeCalibration | None = None,
) -> PixelSizeProbeResult:
    """Apply the three-tier verdict to a collected probe set.

    The caller is responsible for invoking the per-source readers and
    assembling the probe sequence; this dispatcher does no I/O.
    :func:`ciliascope.io.calibration.pixel_size_probes.resolve_file_pixel_size`
    does both steps for a sample's files and is what every entry point
    calls.

    Parameters
    ----------
    probes : Sequence[tuple[PixelSizeCalibration, SourceEncodingPrecision]]
        ``(calibration, encoding_precision)`` pairs, where the precision is
        the half-unit derived at parse time from the source's on-disk
        encoding string (see :class:`SourceEncodingPrecision`).
    image_path : Path | None
        Forwarded into the conflict-error context for traceability when
        the conflict tier fires. ``None`` when the call has no backing
        file (a synthetic test fixture).
    sidecar_problems : Sequence[str]
        Copied onto the result.
    out_of_range : PixelSizeCalibration | None
        An out-of-range value a caller has already found (baseline tags
        the tag reader declined); it is set aside with any found here.

    Returns
    -------
    PixelSizeProbeResult
        The verdict, the resolved value and the record of every probe.

    Raises
    ------
    CiliaScopeError
        With code ``PIXEL_SIZE_CONFLICT`` (:func:`raise_pixel_size_conflict`)
        in the three cases listed in the Notes.

    Notes
    -----
    Two probes agree when they differ by no more than the sum of their
    half-units
    (:func:`~ciliascope.io.calibration.source_encoding_precision.agree_within_half_units`).

    Which source is resolved, among all probes in agreement or among the
    disagreeing ones in a warning:

    1. A pixel size ImageJ metadata states is left out when it disagrees
       with a reading the acquisition wrote (an OME block, corrected for
       its divisor or not, a Keyence block, a Leica sidecar). The scale in
       an ImageJ block is whatever Fiji held when the file was saved (typed
       into Set Scale, carried over by the Global box, left by a resize),
       while those are written from the instrument's calibration; its
       rational is also the most finely encoded reading, so rule 3 alone
       would resolve it over the microscope's own record. The acquisition's
       reading is resolved and the ImageJ value is listed in
       ``cross_checked_sources``, with the gap between them in the drift.
       Where the two agree, the ImageJ value takes part in rules 2 to 4
       like any other reading.
    2. A Leica sidecar is left out when the image file carries its own
       calibration (OME block, baseline resolution tag, Keyence block, or
       an ImageJ block that rule 1 has not left out).
       A sidecar is matched to an image by filename stem in a neighbouring
       folder, so it can belong to another acquisition, which metadata
       inside the file cannot. The lab's existing packages also record the
       in-file value, so every entry point keeps producing the same number
       for the same instrument and packages keep grouping together. The
       sidecar is resolved only when the file carries no usable
       calibration; otherwise it is listed in ``cross_checked_sources``
       and its finer precision is still reported among the probes.
    3. Of the remaining sources whose rounding is known, the one with the
       smallest half-unit is a candidate. Every remaining source whose
       rounding is unknown (see :class:`SourceEncodingPrecision`) is a
       candidate too: it cannot be called finer or coarser than another.
    4. Among the candidates, the one most closely tied to the image is
       resolved (in-file, then sidecar, then the records kept beside it).

    The conflict tier raises ``PIXEL_SIZE_CONFLICT`` in three cases:

    * A Leica sidecar and the image file's own metadata disagree by more
      than ``_XY_ANISOTROPY_REL_TOL`` of their mean, beyond the sum of
      their half-units. Both were written by one acquisition for one
      image, so they can differ by rounding and by the small
      inconsistency measured in that software's own numbers, and by no
      more; a larger gap (a percent, a factor of three) means the sidecar
      describes something else or one of the two is wrong, and neither
      may be taken silently. The in-file value is listed first and named
      as the suggested source, for the user to confirm. When the in-file
      value is the one ImageJ metadata states, which is not preferred to
      what the acquisition wrote (rule 1 above),
      the sidecar is listed first and no source is suggested.
    * A ``sample_metadata.yaml`` or an ``annotation.yaml`` and a value the
      image states for itself (its OME block, resolution tags, ImageJ block
      or Keyence block, or its Leica sidecar) disagree beyond the sum of
      their half-units. An image that states another value than the record
      kept beside it was taken at another pixel size than the record
      describes, and the record does not override it. The image's value is
      listed first and named as the suggested source.
    * Among the disagreeing sources, two candidates that disagree with each
      other are both of unknown rounding, or share the smallest half-unit
      among those of known rounding. Nothing ranks one above the other.

    Probe order is preserved on the returned
    :class:`PixelSizeProbeResult`'s ``calibrations`` and
    ``encoding_precisions`` tuples, so a caller sees back the
    sequence it provided. Verdict and resolution do not depend on
    order (input order only breaks a tie between two probes of one
    source), and ``cross_checked_sources`` is alphabetized.

    Every value a file or a record beside it states passes through here on
    its way to being used, so this is where such a value outside
    ``PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX`` is set aside, whichever reader
    produced it: it is never resolved and never compared.
    It is not the only check against the range. The baseline TIFF readers
    decline such a value before it reaches here, and a value from anywhere
    (typed in the plugin or on the command line, held by a stored package)
    is refused against the same constant by the package writer, the
    command-line verbs, measurement and finalization. The one most closely
    tied to the image is returned on ``out_of_range`` for a surface to
    report; ``out_of_range`` as an argument is such a value a caller has
    already found (baseline tags the tag reader declined). When another
    source still resolves the pixel size, each value set aside is named in
    ``sidecar_problems`` so the resolution says what it ignored.
    """

    set_aside = [] if out_of_range is None else [out_of_range]
    set_aside.extend(
        calibration
        for calibration, _precision in probes
        if not pixel_size_is_plausible(calibration.pixel_size_um)
    )
    if set_aside:
        result = discover_pixel_size_calibration(
            [probe for probe in probes if pixel_size_is_plausible(probe[0].pixel_size_um)],
            image_path=image_path,
            sidecar_problems=sidecar_problems,
        )
        return _with_out_of_range(result, set_aside)

    problems = tuple(sidecar_problems)
    if not probes:
        return PixelSizeProbeResult(
            calibrations=(),
            encoding_precisions=(),
            verdict="no_value",
            resolved=None,
            cross_checked_sources=(),
            tolerance_absolute_um_per_px=0.0,
            drift_warning_absolute_um_per_px=None,
            sidecar_problems=problems,
        )

    calibrations = tuple(probe[0] for probe in probes)
    precisions = tuple(probe[1] for probe in probes)

    if len(probes) == 1:
        calibration, precision = probes[0]
        return PixelSizeProbeResult(
            calibrations=calibrations,
            encoding_precisions=precisions,
            verdict="agreement",
            resolved=calibration,
            cross_checked_sources=(),
            tolerance_absolute_um_per_px=precision.half_unit_absolute_um_per_px,
            drift_warning_absolute_um_per_px=None,
            sidecar_problems=problems,
        )

    return _resolve_multi_probe_verdict(
        calibrations, precisions, image_path=image_path, sidecar_problems=problems
    )


def out_of_range_statement_subject(source: str) -> str:
    """Who states an out-of-range pixel size, with its verb.

    Each surface that reports such a value starts its sentence with this,
    so they all name the source the same way
    (:func:`ciliascope.io.calibration.pixel_size_source_words.pixel_size_source_states`).

    Parameters
    ----------
    source : str
        A pixel-size source key.

    Returns
    -------
    str
        ``OME-TIFF metadata states``, ``TIFF resolution tags state``,
        ``sample_metadata.yaml states`` and so on, one for each source a
        pixel size can come from.
    """

    return pixel_size_source_states(source)


def _with_out_of_range(
    result: PixelSizeProbeResult, set_aside: Sequence[PixelSizeCalibration]
) -> PixelSizeProbeResult:
    """``result`` with the values that were outside the accepted range.

    The one most closely tied to the image goes on ``out_of_range``. When
    the result resolved a pixel size from another source, every value set
    aside is also named in ``sidecar_problems``; when it resolved nothing,
    the others are, so that none is dropped without a word.
    """

    ordered = sorted(set_aside, key=lambda calibration: _proximity(calibration.source))
    primary = ordered[0]
    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    named = ordered if result.resolved is not None else ordered[1:]
    problems = result.sidecar_problems + tuple(
        f"{out_of_range_statement_subject(calibration.source)} "
        f"{pixel_size_value_text(calibration.pixel_size_um)} µm/px, outside "
        f"the accepted {low:g} to {high:g} µm/px, so it was not used."
        for calibration in named
    )
    return replace(result, out_of_range=primary, sidecar_problems=problems)


def _resolve_multi_probe_verdict(
    calibrations: tuple[PixelSizeCalibration, ...],
    precisions: tuple[SourceEncodingPrecision, ...],
    *,
    image_path: Path | None,
    sidecar_problems: tuple[str, ...],
) -> PixelSizeProbeResult:
    n_probes = len(calibrations)
    loosest_half_unit = max(
        precision.half_unit_absolute_um_per_px for precision in precisions
    )

    _refuse_sidecar_far_from_in_file_value(
        calibrations,
        precisions,
        image_path=image_path,
        tolerance_absolute_um_per_px=loosest_half_unit,
    )
    _refuse_folder_record_contradicting_image(
        calibrations,
        precisions,
        image_path=image_path,
        tolerance_absolute_um_per_px=loosest_half_unit,
    )

    disagreeing_indices: set[int] = set()
    for i in range(n_probes):
        for j in range(i + 1, n_probes):
            if _pair_disagrees(calibrations, precisions, i, j):
                disagreeing_indices.add(i)
                disagreeing_indices.add(j)

    if not disagreeing_indices:
        resolved_index = _resolved_index(
            calibrations, precisions, range(n_probes)
        )
        verdict: _ProbeVerdict = "agreement"
        largest_gap = None
    else:
        if _unranked_pair_disagrees(calibrations, precisions, disagreeing_indices):
            raise_pixel_size_conflict(
                image_path=image_path,
                calibrations=calibrations,
                tolerance_absolute_um_per_px=loosest_half_unit,
            )
        resolved_index = _resolved_index(
            calibrations, precisions, sorted(disagreeing_indices)
        )
        verdict = "warning"
        largest_gap = max(
            abs(
                calibrations[resolved_index].pixel_size_um
                - calibrations[idx].pixel_size_um
            )
            for idx in range(n_probes)
            if idx != resolved_index
        )

    cross_checked = tuple(
        sorted(
            cal.source
            for idx, cal in enumerate(calibrations)
            if idx != resolved_index
        )
    )
    return PixelSizeProbeResult(
        calibrations=calibrations,
        encoding_precisions=precisions,
        verdict=verdict,
        resolved=calibrations[resolved_index],
        cross_checked_sources=cross_checked,
        tolerance_absolute_um_per_px=loosest_half_unit,
        drift_warning_absolute_um_per_px=largest_gap,
        sidecar_problems=sidecar_problems,
    )


def _refuse_sidecar_far_from_in_file_value(
    calibrations: tuple[PixelSizeCalibration, ...],
    precisions: tuple[SourceEncodingPrecision, ...],
    *,
    image_path: Path | None,
    tolerance_absolute_um_per_px: float,
) -> None:
    """Raise the conflict error when a sidecar contradicts the image file.

    The in-file value is listed first and suggested, except when it is the
    one ImageJ metadata states. A scale saved from ImageJ is not preferred
    to what the acquisition wrote, and a sidecar matched by name may be
    another image's, so then the sidecar is listed first and no source is
    suggested: the person chooses. The file's other readings are compared
    with the sidecar before its ImageJ reading, so which conflict is
    reported does not depend on the order of the probes.
    """

    in_file_indices = sorted(
        (i for i, cal in enumerate(calibrations) if cal.source in _IN_FILE_SOURCES),
        key=lambda i: (calibrations[i].source == "imagej_metadata", i),
    )
    for i in in_file_indices:
        in_file = calibrations[i]
        for j, sidecar in enumerate(calibrations):
            if sidecar.source not in _NAME_MATCHED_SIDECAR_SOURCES:
                continue
            if not _pair_disagrees(calibrations, precisions, i, j):
                continue
            gap = abs(in_file.pixel_size_um - sidecar.pixel_size_um)
            mean_value = (in_file.pixel_size_um + sidecar.pixel_size_um) * 0.5
            if gap <= _XY_ANISOTROPY_REL_TOL * mean_value:
                continue
            from_imagej = in_file.source == "imagej_metadata"
            others = tuple(
                cal for k, cal in enumerate(calibrations) if k not in (i, j)
            )
            ordered = ((sidecar, in_file) if from_imagej else (in_file, sidecar)) + others
            raise_pixel_size_conflict(
                image_path=image_path,
                calibrations=ordered,
                tolerance_absolute_um_per_px=tolerance_absolute_um_per_px,
                reason=(
                    f"The {pixel_size_source_label(sidecar.source)} matched to "
                    f"{conflict_image_words(image_path)} by name states "
                    f"{pixel_size_value_text(sidecar.pixel_size_um)} µm/px and "
                    f"the image's {pixel_size_source_states(in_file.source)} "
                    f"{pixel_size_value_text(in_file.pixel_size_um)} µm/px, "
                    "further apart than rounding or the acquisition "
                    "software's own inconsistency explains, so the sidecar "
                    "may belong to another acquisition"
                    f"{_besides(ordered[2:])}."
                ),
                suggested_source=None if from_imagej else in_file.source,
            )


def _refuse_folder_record_contradicting_image(
    calibrations: tuple[PixelSizeCalibration, ...],
    precisions: tuple[SourceEncodingPrecision, ...],
    *,
    image_path: Path | None,
    tolerance_absolute_um_per_px: float,
) -> None:
    """Raise the conflict error when a record kept beside an image contradicts it.

    A ``sample_metadata.yaml`` states one pixel size for every image in its
    folder, and an ``annotation.yaml`` the one its annotator worked at. An
    image whose own metadata (its OME block, resolution tags, ImageJ block
    or Keyence block) or whose acquisition sidecar states a value further
    from such a record than the two values' rounding allows was taken at
    another pixel size than the record describes, for instance at another
    objective. Neither statement may then be taken silently: the image's
    value is listed first and suggested, for a person to confirm or
    replace.
    """

    for i, record in enumerate(calibrations):
        if record.source not in _KEPT_RECORD_SOURCES:
            continue
        for j, stated in enumerate(calibrations):
            if stated.source not in _IMAGE_STATED_SOURCES:
                continue
            if not _pair_disagrees(calibrations, precisions, i, j):
                continue
            ordered = (stated, record) + tuple(
                cal for k, cal in enumerate(calibrations) if k not in (i, j)
            )
            raise_pixel_size_conflict(
                image_path=image_path,
                calibrations=ordered,
                tolerance_absolute_um_per_px=tolerance_absolute_um_per_px,
                reason=(
                    _KEPT_RECORD_STATEMENTS[record.source].format(
                        image=conflict_image_words(image_path)
                    )
                    + f" {pixel_size_value_text(record.pixel_size_um)} µm/px"
                    f"{_KEPT_RECORD_SCOPES[record.source]}, and the image's "
                    f"{pixel_size_source_states(stated.source)} "
                    f"{pixel_size_value_text(stated.pixel_size_um)} µm/px, "
                    "further apart than the rounding of either value "
                    "explains, and a value kept beside an image does not "
                    f"replace what the image states{_besides(ordered[2:])}."
                ),
                suggested_source=stated.source,
            )


def _besides(others: Sequence[PixelSizeCalibration]) -> str:
    """The closing clause naming the sources a conflict is not about.

    Empty when the two sources in conflict are all there are; otherwise
    ``; besides these, TIFF resolution tags state 0.0913 µm/px``, so the
    sentence lists every value a person may choose from.
    """

    if not others:
        return ""
    return f"; besides these, {stated_values_text(others)}"


def _pair_disagrees(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
    i: int,
    j: int,
) -> bool:
    """Whether probes ``i`` and ``j`` differ by more than the sum of their half-units."""
    return not agree_within_half_units(
        calibrations[i].pixel_size_um,
        precisions[i].half_unit_absolute_um_per_px,
        calibrations[j].pixel_size_um,
        precisions[j].half_unit_absolute_um_per_px,
    )


def _imagej_indices_contradicted_by_the_acquisition(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
) -> set[int]:
    """The ImageJ readings that disagree with a reading the acquisition wrote."""

    return {
        i
        for i, calibration in enumerate(calibrations)
        if calibration.source == "imagej_metadata"
        and any(
            other.source in _ACQUISITION_WRITTEN_SOURCES
            and _pair_disagrees(calibrations, precisions, i, j)
            for j, other in enumerate(calibrations)
        )
    }


def _eligible_indices(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
    indices: Sequence[int],
) -> list[int]:
    """The ``indices`` that may be resolved.

    An ImageJ reading that disagrees with a reading the acquisition wrote
    is left out. The acquisition reading it disagrees with is one of the
    disagreeing ``indices`` too, so something always remains. A
    name-matched sidecar is then left out when the file carries a
    calibration of its own other than such an ImageJ reading, unless that
    would leave nothing.
    """

    outranked = _imagej_indices_contradicted_by_the_acquisition(
        calibrations, precisions
    )
    remaining = [idx for idx in indices if idx not in outranked] or list(indices)
    has_in_file = any(
        cal.source in _IN_FILE_SOURCES
        for idx, cal in enumerate(calibrations)
        if idx not in outranked
    )
    eligible = [
        idx
        for idx in remaining
        if not (
            has_in_file
            and calibrations[idx].source in _NAME_MATCHED_SIDECAR_SOURCES
        )
    ]
    return eligible or remaining


def _candidate_indices(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
    indices: Sequence[int],
) -> list[int]:
    """The sources that may be resolved: the finest of known rounding (all of
    them when several share the smallest half-unit) and every one of unknown
    rounding."""

    eligible = _eligible_indices(calibrations, precisions, indices)
    known = [idx for idx in eligible if precisions[idx].rounding_known]
    candidates = [idx for idx in eligible if not precisions[idx].rounding_known]
    if known:
        finest = min(precision_rank(precisions[idx]) for idx in known)
        candidates.extend(
            idx for idx in known if precision_rank(precisions[idx]) == finest
        )
    return sorted(candidates)


def _resolved_index(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
    indices: Sequence[int],
) -> int:
    """The candidate most closely tied to the image; input order breaks a tie
    between two probes of one source."""

    candidates = _candidate_indices(calibrations, precisions, indices)
    return min(
        candidates, key=lambda idx: (_proximity(calibrations[idx].source), idx)
    )


def _unranked_pair_disagrees(
    calibrations: Sequence[PixelSizeCalibration],
    precisions: Sequence[SourceEncodingPrecision],
    disagreeing_indices: set[int],
) -> bool:
    """Whether two candidates that nothing ranks apart disagree with each other.

    Two candidates are unranked when both are of unknown rounding or both
    are of known rounding (they then share the smallest half-unit). A
    candidate of unknown rounding and one of known rounding are ranked by
    how closely each is tied to the image.
    """

    candidates = _candidate_indices(
        calibrations, precisions, sorted(disagreeing_indices)
    )
    return any(
        precisions[i].rounding_known == precisions[j].rounding_known
        and _pair_disagrees(calibrations, precisions, i, j)
        for position, i in enumerate(candidates)
        for j in candidates[position + 1 :]
    )
