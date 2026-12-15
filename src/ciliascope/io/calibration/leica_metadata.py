"""Reader for Leica LAS sidecar XML calibration and acquisition metadata.

Handles both verbose (``<image>_Properties.xml``) and compact (``<image>.xlif``,
``<image>.xml``) ``DimensionDescription`` forms by attribute dispatch. Contributes a
``leica_xml`` probe to the cross-source dispatcher and optional microscope/objective
provenance. Does not read ``.lif``, ``.lof``, or ``.xlef`` pixel sizes.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import tifffile

from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.io.calibration.pixel_size_calibration import (
    _XY_ANISOTROPY_REL_TOL,
    PixelSizeCalibration,
    _xy_axes_agree,
)
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision
from ciliascope.io.source.channel_conventions import filename_stem
from ciliascope.io.source.channel_naming import NoMatchingConvention, _resolve_convention_for
from ciliascope.knowledge.types import ChannelConvention

# The verbose form's Unit is the literal Greek-letter mu followed by
# "m"; some authoring tools emit the ASCII "u" form instead. Both are
# accepted because they are the same physical unit; the readers'
# downstream consumers see only the post-parse PixelSizeCalibration in
# µm/px and never branch on the on-disk unit-string variant.
_VERBOSE_UM_UNITS: frozenset[str] = frozenset({"µm", "um"})

# The X/Y isotropy bound is shared with the OME and baseline TIFF readers
# and derived beside its definition from Leica compact-form measurements.
# The reader returns X as the canonical pixel size; an X/Y difference within
# the bound is orders of magnitude below per-cilium measurement precision,
# so the choice of axis has no measurement consequence. Parsed-precision
# half-units larger than the bound (the verbose form's 5e-4 µm/px for a
# 3-decimal-place ``Voxel``) still widen the tolerance, because the shared
# check takes the largest of its terms.
_LEICA_COMPACT_AXIS_ANISOTROPY_REL_TOL: float = _XY_ANISOTROPY_REL_TOL

# DimensionDescription DimID values for X and Y. The verbose form uses
# named axes; the compact form uses 1-indexed integer axes. Y agreement
# follows X agreement and uses the same precision derivation.
_X_DIM_IDS: tuple[str, ...] = ("X", "1")
_Y_DIM_IDS: tuple[str, ...] = ("Y", "2")


class LeicaSidecarMalformed(Exception):
    """Raised when a matched Leica sidecar exists but fails verbose/compact XML, unit,
    value, or consistency checks.
    """


def _unit_words(unit: str) -> str:
    """A unit a sidecar states, as a sentence names it."""

    return unit if unit else "no unit"


@dataclass(frozen=True)
class LeicaSidecarResult:
    """Parsed Leica sidecar calibration (X axis in µm/px, source ``leica_xml``),
    precision, sidecar path, optional ``objective_name``/``microscope_model``,
    ``xy_gap_um_per_px``, and ``elements_xy``.
    """

    calibration: PixelSizeCalibration
    encoding_precision: SourceEncodingPrecision
    sidecar_path: Path
    objective_name: str | None
    microscope_model: str | None
    xy_gap_um_per_px: float = 0.0
    elements_xy: tuple[int, int] | None = None

    @property
    def pixel_size_precision(self) -> SourceEncodingPrecision:
        """The X encoding's precision widened to the X-Y gap."""
        return self.encoding_precision.widened_to(self.xy_gap_um_per_px)


def _find_metadata_dir(image_dir: Path) -> Path | None:
    """Return the sibling ``MetaData``/``Metadata`` directory under ``image_dir``
    (case-insensitive), or ``None``.
    """

    if not image_dir.is_dir():
        return None
    # The name is compared first: it costs nothing, while asking whether an
    # entry is a directory reads the disk once per file of the image folder,
    # and this search runs for every field of a folder.
    for entry in image_dir.iterdir():
        if entry.name.lower() == "metadata" and entry.is_dir():
            return entry
    return None


def _existing_sidecar_paths(
    image_path: Path,
    base_stem: str,
    file_reads: PixelSizeFileReads | None = None,
) -> tuple[Path, ...]:
    """Return existing adjacent sidecars for ``base_stem`` in tie-break order:
    ``_Properties.xml``, ``.xlif``, ``.xml``.
    """

    metadata_dir = (
        _find_metadata_dir(image_path.parent)
        if file_reads is None
        else file_reads.metadata_dir(image_path.parent, _find_metadata_dir)
    )
    if metadata_dir is None:
        return ()
    candidates = (
        metadata_dir / f"{base_stem}_Properties.xml",
        metadata_dir / f"{base_stem}.xlif",
        metadata_dir / f"{base_stem}.xml",
    )
    return tuple(candidate for candidate in candidates if candidate.is_file())


def _parse_xml(path: Path) -> ET.Element:
    try:
        return ET.parse(str(path)).getroot()
    except ET.ParseError as err:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} is not well-formed XML."
        ) from err


def _find_dim_element(root: ET.Element, dim_ids: tuple[str, ...]) -> ET.Element | None:
    """Return the first ``DimensionDescription`` element in ``root`` whose ``DimID`` is
    in ``dim_ids``, or ``None``.
    """

    for elem in root.iter("DimensionDescription"):
        if elem.get("DimID") in dim_ids:
            return elem
    return None


@dataclass(frozen=True)
class _AxisReading:
    """Exact rational (``Fraction``) and float pixel-size reading (µm/px) for one
    ``DimensionDescription`` axis.

    ``agreement_allowance_um`` is a half-unit for rounded values and a full unit for
    ``Voxel`` (which LAS may truncate), while ``half_unit_um`` remains the encoding
    precision used to pick the finest source.
    """

    value: float
    precision: SourceEncodingPrecision
    pixel_size_um: Fraction
    half_unit_um: Fraction
    n_elements: int | None
    agreement_allowance_um: Fraction


_PLAIN_DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)")


def _positive_decimal(text: str, path: Path, *, what: str) -> Decimal:
    """Parse ``text`` as a positive finite ``Decimal`` representable as a finite
    positive float, or raise ``LeicaSidecarMalformed``.
    """

    stated = f"The Leica sidecar {path.name} states {what} of {text.strip()}"
    try:
        parsed = Decimal(text.strip())
    except InvalidOperation as err:
        raise LeicaSidecarMalformed(f"{stated}, which is not a number.") from err
    if not parsed.is_finite():
        raise LeicaSidecarMalformed(f"{stated}, which is not a finite number.")
    as_float = float(parsed)
    if not math.isfinite(as_float):
        raise LeicaSidecarMalformed(
            f"{stated}, which is too large to be a physical quantity."
        )
    if as_float <= 0:
        raise LeicaSidecarMalformed(f"{stated}, which is not positive.")
    return parsed


def _last_digit_unit(parsed: Decimal) -> Fraction:
    """The value of one unit in the last written digit of ``parsed``."""

    exponent = parsed.as_tuple().exponent
    assert isinstance(exponent, int)  # finite, checked by the caller
    return Fraction(10) ** exponent


def _parse_length_and_count(
    elem: ET.Element,
    path: Path,
) -> tuple[Decimal, int]:
    """Parse required ``Length`` (positive finite ``Decimal``) and ``NumberOfElements``
    (positive ``int``), raising ``LeicaSidecarMalformed`` on defects.
    """

    length_str = elem.get("Length")
    n_str = elem.get("NumberOfElements")
    assert length_str is not None and n_str is not None
    length = _positive_decimal(length_str, path, what="an axis length")
    try:
        n_elements = int(n_str)
    except ValueError as err:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} states a pixel count of "
            f"{n_str.strip()} along an axis, which is not a whole number."
        ) from err
    if n_elements <= 0:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} states a pixel count of "
            f"{n_elements} along an axis, which is not positive."
        )
    return length, n_elements


def _optional_count(elem: ET.Element) -> int | None:
    """The element count of an axis, or ``None`` when it is absent or unusable."""

    n_str = elem.get("NumberOfElements")
    if n_str is None:
        return None
    try:
        n_elements = int(n_str)
    except ValueError:
        return None
    return n_elements if n_elements > 0 else None


def _parse_axis(
    elem: ET.Element,
    path: Path,
) -> tuple[float, SourceEncodingPrecision]:
    """Derive pitch from Length / (NumberOfElements − 1). Compact records use metres and
    need at least two samples. For verbose records in µm, check agreement with Voxel
    and prefer the finer reading. A single sample requires Voxel.
    """

    reading = _read_axis(elem, path)
    return reading.value, reading.precision


def _read_axis(elem: ET.Element, path: Path) -> _AxisReading:
    """:func:`_parse_axis` with the exact values kept beside the floats."""

    try:
        return _read_axis_unguarded(elem, path)
    except (ValueError, ArithmeticError) as err:
        # ``ArithmeticError`` covers ``OverflowError`` and the decimal
        # module's signals. Callers catch one exception type for a sidecar
        # they cannot use, so nothing else may escape from a written value.
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} holds a value that cannot be read "
            "as a pixel size."
        ) from err


def _read_axis_unguarded(elem: ET.Element, path: Path) -> _AxisReading:
    voxel_str = elem.get("Voxel")
    length_str = elem.get("Length")
    n_str = elem.get("NumberOfElements")
    unit = (elem.get("Unit") or "").strip()

    if voxel_str is not None:
        if unit not in _VERBOSE_UM_UNITS:
            raise LeicaSidecarMalformed(
                f"The Leica sidecar {path.name} states its pixel size in "
                f"{_unit_words(unit)}, where micrometres are expected."
            )
        if _PLAIN_DECIMAL.fullmatch(voxel_str.strip()) is None:
            raise LeicaSidecarMalformed(
                f"The Leica sidecar {path.name} states a pixel size of "
                f"{voxel_str.strip()}, which is not a plain decimal number of "
                "micrometres."
            )
        voxel = _positive_decimal(voxel_str, path, what="a pixel size")
        voxel_unit = _last_digit_unit(voxel)
        voxel_reading = _AxisReading(
            value=float(voxel),
            precision=SourceEncodingPrecision.from_decimal_string(voxel_str),
            pixel_size_um=Fraction(voxel),
            half_unit_um=voxel_unit / 2,
            n_elements=_optional_count(elem),
            agreement_allowance_um=voxel_unit,
        )
        if length_str is None or n_str is None:
            return voxel_reading
        length_um, n_elements = _parse_length_and_count(elem, path)
        if n_elements == 1:
            return voxel_reading
        # ``Unit`` is the unit of ``Length``, checked above to be µm. On
        # the real per-image exports of one widefield instrument the
        # element reads ``Length="221.88"``, ``NumberOfElements="2432"``,
        # ``Voxel="0.091"``: 221.88 / 2431 = 0.0912711 µm/px, which agrees
        # with ``Voxel`` and lies within 1e-6 µm/px of the compact sidecar
        # written for the same image, where 221.88 / 2432 misses the
        # compact value by 3.7e-5. Bio-Formats, at commit 2d6c690, has no
        # reader for ``_Properties.xml`` and no use of a ``Voxel`` attribute
        # of ``DimensionDescription``, so the divisor here rests on the
        # compact form's sources below and on that agreement.
        pitches = n_elements - 1
        length_reading = _AxisReading(
            value=float(length_um) / pitches,
            precision=SourceEncodingPrecision.from_verbose_length(
                length_str, n_elements
            ),
            pixel_size_um=Fraction(length_um) / pitches,
            half_unit_um=_last_digit_unit(length_um) / 2 / pitches,
            n_elements=n_elements,
            agreement_allowance_um=_last_digit_unit(length_um) / 2 / pitches,
        )
        # ``Voxel`` is allowed a whole unit of its last digit, not half.
        # Nothing on disk shows whether the software rounds the pixel size
        # to three decimals or truncates it: every real file reads 0.091
        # for a pixel size near 0.09127, which both would produce. A
        # truncated 0.091 stands for anything up to 0.092, so the check
        # admits either convention, and so does the comparison between
        # sidecars in :func:`read_leica_calibration_from_sidecar`. The
        # comparison is exact, on the written digits.
        gap = abs(voxel_reading.pixel_size_um - length_reading.pixel_size_um)
        allowance = (
            voxel_reading.agreement_allowance_um
            + length_reading.agreement_allowance_um
        )
        if gap > allowance:
            raise LeicaSidecarMalformed(
                f"The Leica sidecar {path.name} states two pixel sizes that "
                f"disagree by more than their rounding: {voxel_str.strip()} "
                f"µm/px directly, and an axis length of {length_str.strip()} µm "
                f"across {n_elements} pixels, which gives "
                f"{pixel_size_value_text(length_reading.value)} µm/px."
            )
        if length_reading.half_unit_um < voxel_reading.half_unit_um:
            return length_reading
        return replace(voxel_reading, n_elements=n_elements)

    if length_str is None or n_str is None:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} does not state both the length "
            "and the pixel count of an image axis."
        )
    if unit != "m":
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} states an axis length in "
            f"{_unit_words(unit)}, where metres are expected."
        )
    length_m, n_elements = _parse_length_and_count(elem, path)
    if n_elements == 1:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {path.name} records a single element along an "
            "image axis, which spans no pixel pitch, so no pixel size follows "
            "from it."
        )
    # ``Length`` is the distance from the centre of the first element to
    # the centre of the last, so it spans ``NumberOfElements - 1`` pixel
    # pitches, not ``NumberOfElements``. Dividing by the element count
    # reads the pixel size low by a factor (N - 1) / N: 0.041 percent on a
    # 2432-pixel axis, and by a different factor on each axis of a
    # non-square image.
    #
    # Check on one instrument's files: the resolution tags the same
    # software wrote into each TIFF equal ``Length / (N - 1)`` to within
    # the rounding of the two encodings, and miss ``Length / N`` by 32 to
    # 38 times the tag's rounding on a 63x field, by 198 to 411 times on
    # a slide overview and by 791 to 105,091 times on its pyramid levels.
    #
    # References for the divisor:
    #
    # - Bio-Formats (github.com/ome/bioformats, commit
    #   2d6c6909a721ee60564a279e5e9f4eb9c1ea9912) divides by ``len - 1`` in
    #   components/formats-gpl/src/loci/formats/in/LIFReader.java, lines
    #   2261 to 2265, and by ``size - 1`` in
    #   components/formats-gpl/src/loci/formats/in/LeicaMicrosystemsMetadata/Dimension.java,
    #   lines 100 to 101, which serves the ``.xlef`` / ``.xlif`` / ``.lof``
    #   reader. Both name the quotient by the element count "off by one"
    #   and give a single-element dimension no pitch.
    # - The divisor was set there by a Leica Microsystems developer (commit
    #   e8c032600e5e2979b3e5fa8b075bfbdb630191d0): "LAS X measures from the
    #   center of the top left pixel to the center of the bottom right
    #   pixel".
    # - The Bio-Formats format page for Leica LIF
    #   (bio-formats.readthedocs.io/en/stable/formats/leica-lif.html) calls
    #   division by the pixel count "inconsistent with the official Leica
    #   LIF specification documents"; that specification is not public.
    # - readlif (github.com/Arcadia-Science/readlif, commit
    #   9bfd7e5edf1b7ac67806a0ec11223bb9368c4b20, readlif/reader.py line
    #   654) and liffile (github.com/cgohlke/liffile, commit
    #   afaab0132d9d917960c6f060acf446f92457f774, liffile/liffile.py lines
    #   1746 to 1751) use the same convention.
    # - One file at the Bio-Formats commit still divides by the element
    #   count: LeicaHandler.java, line 411, the XML handler of the reader
    #   for the older Leica TCS TIFF format, which the divisor commit did
    #   not touch.
    pitches = n_elements - 1
    return _AxisReading(
        value=float(length_m) / pitches * 1.0e6,
        precision=SourceEncodingPrecision.from_compact_length(length_str, n_elements),
        pixel_size_um=Fraction(length_m) / pitches * 10**6,
        half_unit_um=_last_digit_unit(length_m) / 2 / pitches * 10**6,
        n_elements=n_elements,
        agreement_allowance_um=_last_digit_unit(length_m) / 2 / pitches * 10**6,
    )


def _axes_agree(x: _AxisReading, y: _AxisReading) -> bool:
    """Return whether Leica X and Y axis readings agree within exact half-unit sum or
    ``_LEICA_COMPACT_AXIS_ANISOTROPY_REL_TOL`` of their mean.
    """

    if abs(x.pixel_size_um - y.pixel_size_um) <= x.half_unit_um + y.half_unit_um:
        return True
    return _xy_axes_agree(
        x.value,
        x.precision.half_unit_absolute_um_per_px,
        y.value,
        y.precision.half_unit_absolute_um_per_px,
    )


_OBJECTIVE_NAME_KEYS: tuple[str, ...] = ("ObjectiveName", "Objective", "LensName")
_MICROSCOPE_KEYS: tuple[str, ...] = ("MicroscopeModel", "Model", "Microscope")


def _find_first_attr(root: ET.Element, names: tuple[str, ...]) -> str | None:
    for elem in root.iter():
        for name in names:
            candidate = elem.get(name)
            if candidate is not None:
                stripped = candidate.strip()
                if stripped:
                    return stripped
    return None


_LEICA_PROPERTIES_SUFFIX = re.compile(r"_Properties$")


def _normalize_base_stem(image_path: Path, base_stem: str) -> str:
    """Strip a trailing ``_Properties`` suffix from ``base_stem`` so sidecar lookup does
    not double-append it.
    """

    return _LEICA_PROPERTIES_SUFFIX.sub("", base_stem)


@dataclass(frozen=True)
class _SidecarReading:
    """The pixel size and acquisition attributes one sidecar file states."""

    path: Path
    x: _AxisReading
    y: _AxisReading
    objective_name: str | None
    microscope_model: str | None


def _read_sidecar(sidecar_path: Path) -> _SidecarReading:
    """Parse one sidecar file; raise ``LeicaSidecarMalformed`` if it cannot be."""

    root = _parse_xml(sidecar_path)

    x_elem = _find_dim_element(root, _X_DIM_IDS)
    y_elem = _find_dim_element(root, _Y_DIM_IDS)
    if x_elem is None and y_elem is None:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {sidecar_path.name} describes neither image "
            "axis."
        )
    if x_elem is None:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {sidecar_path.name} does not describe the "
            "horizontal image axis."
        )
    if y_elem is None:
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {sidecar_path.name} does not describe the "
            "vertical image axis."
        )

    x = _read_axis(x_elem, sidecar_path)
    y = _read_axis(y_elem, sidecar_path)

    if not _axes_agree(x, y):
        raise LeicaSidecarMalformed(
            f"The Leica sidecar {sidecar_path.name} states "
            f"{pixel_size_value_text(x.value)} µm/px across and "
            f"{pixel_size_value_text(y.value)} µm/px down, so its pixels are "
            "not square."
        )

    return _SidecarReading(
        path=sidecar_path,
        x=x,
        y=y,
        objective_name=_find_first_attr(root, _OBJECTIVE_NAME_KEYS),
        microscope_model=_find_first_attr(root, _MICROSCOPE_KEYS),
    )


def read_leica_calibration_from_sidecar(
    image_path: Path,
    *,
    base_stem: str,
    file_reads: PixelSizeFileReads | None = None,
) -> LeicaSidecarResult | None:
    """Read adjacent Leica sidecars in MetaData or Metadata. Require isotropic axes and
    agreement within the summed encoding allowances. Prefer the finest calibration,
    filling missing microscope and objective names from the others. Raise
    LeicaSidecarMalformed on unreadable or contradictory data.
    """

    normalized_stem = _normalize_base_stem(image_path, base_stem)
    sidecar_paths = _existing_sidecar_paths(image_path, normalized_stem, file_reads)
    if not sidecar_paths:
        return None

    readings = [
        _read_sidecar(path)
        if file_reads is None
        else file_reads.derived(path, "leica_sidecar", lambda path=path: _read_sidecar(path))
        for path in sidecar_paths
    ]
    finest = min(readings, key=lambda reading: reading.x.half_unit_um)
    for reading in readings:
        gap = abs(reading.x.pixel_size_um - finest.x.pixel_size_um)
        if gap > finest.x.agreement_allowance_um + reading.x.agreement_allowance_um:
            raise LeicaSidecarMalformed(
                "Two Leica sidecars of one image state pixel sizes that "
                f"disagree by more than their rounding: {finest.path.name} "
                f"states {pixel_size_value_text(finest.x.value)} µm/px and "
                f"{reading.path.name} states "
                f"{pixel_size_value_text(reading.x.value)} µm/px."
            )

    in_reading_order = [finest, *(r for r in readings if r is not finest)]
    objective_name = next(
        (r.objective_name for r in in_reading_order if r.objective_name), None
    )
    microscope_model = next(
        (r.microscope_model for r in in_reading_order if r.microscope_model), None
    )
    elements_xy = (
        (finest.x.n_elements, finest.y.n_elements)
        if finest.x.n_elements is not None and finest.y.n_elements is not None
        else None
    )

    return LeicaSidecarResult(
        calibration=PixelSizeCalibration(
            pixel_size_um=finest.x.value,
            source="leica_xml",
        ),
        encoding_precision=finest.x.precision,
        sidecar_path=finest.path,
        objective_name=objective_name,
        microscope_model=microscope_model,
        xy_gap_um_per_px=abs(finest.x.value - finest.y.value),
        elements_xy=elements_xy,
    )


def _sidecar_stem_for_sources(
    source_paths: Sequence[Path],
    channel_conventions: Sequence[ChannelConvention] | None,
) -> tuple[Path, str] | None:
    """Return ``(first_path, base_stem)`` with the Leica channel suffix and ``.ome``
    stripped, or ``None`` if no Leica convention matches.
    """

    if not source_paths:
        return None
    first_path = Path(source_paths[0])
    try:
        convention = (
            _resolve_convention_for(first_path, registry=channel_conventions)
            if channel_conventions is not None
            else _resolve_convention_for(first_path)
        )
    except NoMatchingConvention:
        return None
    if convention.vendor != "leica":
        return None
    # The image's name, without an OME-TIFF's ``.ome`` marker: the sidecar
    # of ``Image001_ch00.ome.tif`` is ``Image001_Properties.xml``.
    stem = filename_stem(first_path.name)
    stem_match = re.search(convention.sibling_pattern, stem)
    base_stem = stem[: stem_match.start()] if stem_match is not None else stem
    return first_path, base_stem


@dataclass(frozen=True)
class LeicaSidecarLookup:
    """Outcome of Leica sidecar lookup: ``sidecar`` if usable, or ``problem`` (and
    ``malformed=True`` for parse defects vs pixel-count mismatches).
    """

    sidecar: LeicaSidecarResult | None
    problem: str | None = None
    malformed: bool = False


def _image_width_and_height(image_path: Path) -> tuple[int, int] | None:
    """Pixel counts of the first page of a TIFF, or ``None`` if unreadable."""

    if image_path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    try:
        with tifffile.TiffFile(str(image_path)) as tif:
            page = tif.pages[0]
            return int(page.imagewidth), int(page.imagelength)
    except (OSError, ValueError, IndexError, tifffile.TiffFileError):
        return None


def usable_leica_sidecar_for_sources(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> LeicaSidecarLookup:
    """Find a Leica sidecar for ``source_paths`` and verify its ``NumberOfElements``
    matches the first TIFF's ``(width, height)``.

    Never raises on sidecar content: parse/consistency failures return
    ``malformed=True`` with ``problem``, and dimension mismatches return
    ``malformed=False`` with ``problem``. Skips dimension verification when counts or
    TIFF dimensions are unavailable.
    """

    located = _sidecar_stem_for_sources(source_paths, channel_conventions)
    if located is None:
        return LeicaSidecarLookup(sidecar=None)
    first_path, base_stem = located
    try:
        sidecar = read_leica_calibration_from_sidecar(
            first_path, base_stem=base_stem, file_reads=file_reads
        )
    except LeicaSidecarMalformed as err:
        return LeicaSidecarLookup(
            sidecar=None,
            problem=f"{str(err).strip()} That sidecar was not used.",
            malformed=True,
        )
    if sidecar is None:
        return LeicaSidecarLookup(sidecar=None)
    image_size = (
        _image_width_and_height(first_path)
        if file_reads is None
        else file_reads.reading(first_path).width_and_height()
    )
    if (
        sidecar.elements_xy is not None
        and image_size is not None
        and sidecar.elements_xy != image_size
    ):
        return LeicaSidecarLookup(
            sidecar=None,
            problem=(
                f"The Leica sidecar {sidecar.sidecar_path.name} describes an "
                f"image of {sidecar.elements_xy[0]} by {sidecar.elements_xy[1]} "
                f"pixels, but {first_path.name} is {image_size[0]} by "
                f"{image_size[1]}, so the sidecar belongs to another image and "
                "was not used."
            ),
        )
    return LeicaSidecarLookup(sidecar=sidecar)


LEICA_SIDECAR_METADATA_SOURCE = "leica_sidecar"
"""The metadata source a microscope or objective read from the Leica sidecar records."""

SIDECAR_REPLACEABLE_METADATA_SOURCES: frozenset[str] = frozenset(
    {"folder_name", "folder_name_recipe_derived", "loader_vendor"}
)
"""Sources a Leica sidecar value takes precedence over.

A folder-name guess, or the bare vendor name a filename convention implies,
is weaker evidence of the instrument than the acquisition software's own
record, so the sidecar replaces it. A value typed by hand, read from OME-XML,
supplied by the lab's ``sample_metadata.yaml`` (source ``sidecar``), or already
read from a Leica sidecar is kept.
"""


def leica_acquisition_metadata(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> dict[str, MetadataSlot]:
    """Return ``{"microscope": ..., "objective": ...}`` ``MetadataSlot`` entries (source
    ``leica_sidecar``) from a usable Leica sidecar, or ``{}`` without raising.
    """

    sidecar = usable_leica_sidecar_for_sources(
        source_paths, channel_conventions=channel_conventions, file_reads=file_reads
    ).sidecar
    if sidecar is None:
        return {}
    slots: dict[str, MetadataSlot] = {}
    if sidecar.microscope_model:
        slots["microscope"] = MetadataSlot(
            sidecar.microscope_model, LEICA_SIDECAR_METADATA_SOURCE
        )
    if sidecar.objective_name:
        slots["objective"] = MetadataSlot(
            sidecar.objective_name, LEICA_SIDECAR_METADATA_SOURCE
        )
    return slots


def sidecar_value_replaces(current_value: str | None, current_source: str | None) -> bool:
    """Return whether a Leica sidecar value should replace a field's current value (true
    if blank, unsourced, or in ``SIDECAR_REPLACEABLE_METADATA_SOURCES``).
    """

    if not (current_value or "").strip() or not current_source:
        return True
    return current_source in SIDECAR_REPLACEABLE_METADATA_SOURCES


__all__ = [
    "LEICA_SIDECAR_METADATA_SOURCE",
    "SIDECAR_REPLACEABLE_METADATA_SOURCES",
    "LeicaSidecarLookup",
    "LeicaSidecarMalformed",
    "LeicaSidecarResult",
    "leica_acquisition_metadata",
    "read_leica_calibration_from_sidecar",
    "sidecar_value_replaces",
    "usable_leica_sidecar_for_sources",
]
