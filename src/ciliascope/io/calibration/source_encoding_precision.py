"""Parsed encoding precision for pixel-size sources.

A pixel-size value read from disk carries a precision that depends on
how the source encoded the number. A four-decimal value like
``"0.0913"`` in an annotation YAML is precise to about 5e-5 µm/px (the
half-unit at the last decimal place). A seven-significant-figure
scientific-notation length like ``"2.218776e-04"`` in a compact Leica
XLIF is precise to about 5e-11 m, which divides by the number of pixel
pitches the length spans to yield a much smaller µm/px half-unit. A TIFF
baseline rational whose numerator sits at the largest value the field can
hold carries its information in the denominator alone and is quantised
by that integer. A user typing ``"0.09"`` into the spinbox is claiming
three significant figures, not four.

Some encodings do not say how they were rounded. A TIFF rational of two
ordinary integers does not show which integer its writer rounded; a
decimal with more digits than a float holds is a printed float, not a
measurement stated to seventeen places; and an OME-XML ``PhysicalSizeX``
is a printed float whatever its length, because its writers print the
float they hold in its shortest form (:meth:`SourceEncodingPrecision.from_ome_xml_string`
gives the sources). Such a value is taken at face
value, with the float quantum as its half-unit, and marked as having
unknown rounding (``rounding_known`` false); it is never ranked as finer
than a source whose rounding is known.

The rules every comparison in the readers and the cross-source dispatcher
(`discover_pixel_size_calibration`) uses are stated once, here:

* Two values agree when they differ by no more than the sum of their
  half-units (:func:`agree_within_half_units`). Each was rounded on its
  own, so two correct roundings of one true value can lie that far apart.
* One source is finer than another when its rounding is known and the
  other's is not, or, both alike in that, when its half-unit is smaller
  (:func:`precision_rank`).

Each source's half-unit traces to the on-disk encoding string it was
parsed from, and the derivation lives in this module's classmethods as
re-runnable code rather than as algebra in a comment.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Literal

_SCIENTIFIC_NOTATION_RE = re.compile(r"[eE][+-]?\d+")

_SourceEncodingPrecisionDerivation = Literal[
    "decimal_string",
    "compact_length",
    "verbose_length",
    "tiff_rational",
    "imagej_rational",
    "ome_xml_string",
    "keyence_nm",
]

# OME-XML PhysicalSizeX unit conversions to µm. The OME data model
# allows a small fixed vocabulary of length units; the conversion
# factors below are exact in the SI sense and use Python floats
# rather than Decimal because the only consumer is a float multiply
# at the dispatcher boundary.
_OME_UNIT_TO_UM: dict[str, float] = {
    "µm": 1.0,
    "um": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "nm": 1.0e-3,
    "nanometer": 1.0e-3,
    "nanometers": 1.0e-3,
    "mm": 1.0e3,
    "millimeter": 1.0e3,
    "millimeters": 1.0e3,
    "m": 1.0e6,
    "meter": 1.0e6,
    "meters": 1.0e6,
}


def _decimal_string_half_unit(value_str: str) -> float:
    """Return the half-unit-at-last-decimal-place for a plain decimal.

    Rejects scientific notation: callers that hold a scientific-notation
    encoding string (Leica compact Length, OME-XML with explicit exponent)
    must use :meth:`SourceEncodingPrecision.from_compact_length` or
    :meth:`SourceEncodingPrecision.from_ome_xml_string` with an explicit
    unit, both of which parse the mantissa-and-exponent shape correctly.
    """

    stripped = value_str.strip()
    if not stripped:
        raise ValueError("encoding string is empty")
    if _SCIENTIFIC_NOTATION_RE.search(stripped):
        raise ValueError(
            "from_decimal_string expects a plain decimal (no scientific "
            f"notation); got {value_str!r}. Use from_compact_length for "
            "Leica Length encodings or from_ome_xml_string for OME-XML "
            "PhysicalSize strings that may carry exponents."
        )
    try:
        parsed = Decimal(stripped)
    except InvalidOperation as err:
        raise ValueError(f"could not parse decimal string {value_str!r}") from err
    # Decimal.as_tuple().exponent is the position of the last digit:
    # Decimal("0.0913").as_tuple().exponent == -4, so the last digit's
    # value is 10^-4 and the half-unit is 5e-5.
    exponent = parsed.as_tuple().exponent
    if not isinstance(exponent, int):
        raise ValueError(
            f"decimal string {value_str!r} has non-integer exponent {exponent!r}"
        )
    return 0.5 * 10 ** float(exponent)


def _is_printed_float(value_str: str) -> bool:
    """Whether a decimal string carries more digits than a float holds.

    A binary64 float holds ``sys.float_info.dig`` = 15 significant decimal
    digits. A string with more than that, such as ``"0.09126961233356726"``,
    is the shortest decimal form of some float, written out by a program;
    its last digits identify the float and are not a statement of how
    finely the quantity was known.
    """

    try:
        digits = Decimal(value_str.strip()).as_tuple().digits
    except InvalidOperation:
        return False
    significant = len(digits) - next(
        (index for index, digit in enumerate(digits) if digit != 0), len(digits)
    )
    return significant > sys.float_info.dig


# Largest numerator a TIFF RATIONAL can hold: the field is two unsigned
# 32-bit integers (TIFF 6.0 specification, section 2, field type 5).
_TIFF_RATIONAL_MAX_NUMERATOR = 2**32 - 1

# 2**32 - 1 = 3 * 5 * 17 * 257 * 65537 = 65535 * 65537. A writer that stores
# fractions in lowest terms divides a saturated numerator by the factors it
# shares with the denominator.
_TIFF_RATIONAL_LARGEST_PRIME_FACTOR = 65537


def saturated_tiff_denominator(num: int, denom: int) -> int | None:
    """The integer denominator a saturated-numerator tag was rounded to.

    Parameters
    ----------
    num, denom : int
        Numerator and denominator of the TIFF RATIONAL as stored.

    Returns
    -------
    int | None
        ``denom`` for a tag written as ``(2**32 - 1, denom)``, and the
        denominator of the saturated form for a tag that is that form in
        lowest terms: tifffile stores ``4294967295/39200`` as
        ``858993459/7840``, and this returns 39200 for either. ``None`` for
        any other rational, and when either integer is not positive.

    Notes
    -----
    A reduced tag is recognised when the fraction is in lowest terms and
    its numerator is 65537 times a divisor of 65535, that is, when the
    factor removed from 2**32 - 1 divides 65535 = 3 * 5 * 17 * 257. A
    removed factor that contained 65537 would leave a numerator that
    divides 65535 (1, 3, 5, 255, 257, 13107, 65535 and the like), and those
    are numerators an ordinary writer produces for a whole-number
    resolution, so they cannot be told from a reduced saturated tag and are
    not read as one. The cost is that a saturated tag whose rounded
    denominator happens to be a multiple of 65537, about one tag in 65537,
    is read at face value once it has been reduced.
    """

    if num <= 0 or denom <= 0:
        return None
    if num == _TIFF_RATIONAL_MAX_NUMERATOR:
        return denom
    if (
        _TIFF_RATIONAL_MAX_NUMERATOR % num == 0
        and num % _TIFF_RATIONAL_LARGEST_PRIME_FACTOR == 0
        and math.gcd(num, denom) == 1
    ):
        return denom * (_TIFF_RATIONAL_MAX_NUMERATOR // num)
    return None


# How ImageJ forms a resolution tag (``TiffEncoder.writeScale`` in the
# ImageJ source, ``ij/io/TiffEncoder.java``): the pair is
# ``(int)(resolution * scale)`` over ``(int)scale``, with ``scale``
# 1000000 unless that would take a numerator past the largest Java int,
# 2**31 - 1, in which case ``scale`` is ``(int)((2**31 - 1) / resolution)``
# for the larger of the X and Y resolutions.
_IMAGEJ_RESOLUTION_DENOMINATOR = 1_000_000
_JAVA_INT_MAX = 2**31 - 1


def imagej_truncated_numerator(num: int, denom: int) -> int | None:
    """The integer ImageJ truncated a resolution to, for a tag in its form.

    Parameters
    ----------
    num, denom : int
        Numerator and denominator of the TIFF RATIONAL as stored.

    Returns
    -------
    int | None
        The truncated numerator ``floor(resolution * scale)``, restored to
        the ``1000000`` denominator when the tag was stored in lower terms.
        ``None`` for a rational in neither form below, and when either
        integer is not positive.

    Notes
    -----
    ImageJ's tag is ``floor(resolution * scale)`` over ``scale``, so the
    numerator is the quantity that was truncated and one unit of it is
    the step between neighbouring representable resolutions. Two forms
    are recognised:

    * ``(num, 1000000)``, and the same fraction in lower terms: tifffile
      stores ``10952902/1000000`` as ``5476451/500000``, and this returns
      10952902 for either. A whole-number resolution from another writer
      (``5/1``) has a denominator that divides 1000000 too and cannot be
      told from ImageJ's ``5000000/1000000`` in lowest terms; it is read
      as ImageJ's form, which states it no more finely than one part in
      ``num * 1000000``.
    * A numerator scaled to sit just under 2**31 - 1, which ImageJ writes
      for a resolution above 2147 pixels per unit. With
      ``scale = floor((2**31 - 1) / resolution)`` the numerator
      ``floor(resolution * scale)`` exceeds ``2**31 - 1 - resolution - 1``,
      and ``resolution`` is below ``(num + 1) / denom``; a tag is taken
      as this form when its numerator is inside that range. Only the
      unreduced pair can be recognised.
    """

    if num <= 0 or denom <= 0:
        return None
    # The scaled form is tested first: its denominator can happen to divide
    # 1000000, and a 1000000-denominator tag in lower terms has a numerator
    # of at most 2**30, so it is never in the scaled form's range.
    if num <= _JAVA_INT_MAX and num + (num + 1) // denom + 2 > _JAVA_INT_MAX:
        return num
    if _IMAGEJ_RESOLUTION_DENOMINATOR % denom == 0:
        return num * (_IMAGEJ_RESOLUTION_DENOMINATOR // denom)
    return None


def _leica_length_half_unit(
    length_str: str, n_elements: int, *, length_unit_in_um: float
) -> float:
    """Half-unit for a Leica ``Length`` and ``NumberOfElements`` pair.

    ``length_str`` is the ``Length`` attribute as written: scientific
    notation in meters in the compact ``DimensionDescription`` shape
    (``"2.218776e-04"``), a plain decimal in micrometers in the verbose
    one (``"221.88"``). ``length_unit_in_um`` is the size of that unit in
    µm. ``n_elements`` is the integer pixel count along the axis. The
    length runs from the centre of the first pixel to the centre of the
    last, so it spans ``n_elements - 1`` pixel pitches and the pixel size
    is ``Length / (n_elements - 1)``. The half-unit in µm/px is therefore
    the encoded Length's half-unit (at its least-significant digit)
    divided by ``n_elements - 1`` and scaled to µm. One element spans no
    pitch, so it has no pixel size and no precision.
    """

    if n_elements <= 0:
        raise ValueError(
            f"n_elements must be a positive integer, got {n_elements!r}"
        )
    if n_elements == 1:
        raise ValueError(
            "a length over a single element spans no pixel pitch, so it "
            "carries no pixel-size precision; n_elements must be at least 2"
        )
    stripped = length_str.strip()
    if not stripped:
        raise ValueError("length string is empty")
    try:
        parsed = Decimal(stripped)
    except InvalidOperation as err:
        raise ValueError(f"could not parse length string {length_str!r}") from err
    exponent = parsed.as_tuple().exponent
    if not isinstance(exponent, int):
        raise ValueError(
            f"length string {length_str!r} has non-integer exponent {exponent!r}"
        )
    length_half_unit = 0.5 * 10 ** float(exponent)
    return length_half_unit / (n_elements - 1) * length_unit_in_um


@dataclass(frozen=True)
class SourceEncodingPrecision:
    """Half-unit precision of a pixel-size value as encoded on disk.

    Two values from sources A and B agree when
    ``abs(value_a - value_b) <= prec_a.half_unit + prec_b.half_unit``:
    each was rounded on its own, so two roundings of one true value can
    differ by the sum (:func:`agree_within_half_units`). The dispatcher's
    three-tier verdict (agreement / warning / conflict) uses this pair
    tolerance.

    Attributes
    ----------
    half_unit_absolute_um_per_px : float
        Absolute precision of the decoded µm/px value, derived from the
        on-disk encoding string at parse time. Must be positive and
        finite.
    derivation : _SourceEncodingPrecisionDerivation
        Which classmethod produced the instance. Informational provenance,
        not a wire-format value: the dispatcher does not branch on it;
        downstream consumers can record it to show how each source's
        precision was computed.
    rounding_known : bool
        False for an encoding that does not show how its writer rounded:
        an ordinary TIFF rational, an OME-XML ``PhysicalSizeX``, or a
        decimal with more digits than a float holds. Its half-unit is then
        only the float quantum of the value, and :func:`precision_rank`
        never places it ahead of a source whose rounding is known.

    Raises
    ------
    ValueError
        When ``half_unit_absolute_um_per_px`` is not a positive finite
        number.
    """

    half_unit_absolute_um_per_px: float
    derivation: _SourceEncodingPrecisionDerivation
    rounding_known: bool = True

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.half_unit_absolute_um_per_px)
            or self.half_unit_absolute_um_per_px <= 0
        ):
            raise ValueError(
                "half_unit_absolute_um_per_px must be a positive finite "
                f"number, got {self.half_unit_absolute_um_per_px!r}"
            )

    def widened_to(self, minimum_half_unit_um_per_px: float) -> SourceEncodingPrecision:
        """This precision with a half-unit of at least the given size.

        A reader that accepts X and Y axes some distance apart and returns
        one of them as the isotropic pixel size has stated that value no
        more finely than that distance, whatever the encoding of the axis
        it returned.

        Parameters
        ----------
        minimum_half_unit_um_per_px : float
            Smallest half-unit the result may carry, in µm/px.

        Returns
        -------
        SourceEncodingPrecision
            ``self`` when its half-unit is already at least the minimum;
            otherwise a copy with the minimum as its half-unit and the
            same ``derivation`` and ``rounding_known``.
        """

        if minimum_half_unit_um_per_px <= self.half_unit_absolute_um_per_px:
            return self
        return replace(self, half_unit_absolute_um_per_px=minimum_half_unit_um_per_px)

    @classmethod
    def from_decimal_string(cls, value_str: str) -> SourceEncodingPrecision:
        """Precision of a plain-decimal µm/px string.

        Parameters
        ----------
        value_str : str
            The value as written on disk.

        Returns
        -------
        SourceEncodingPrecision
            Half-unit at the last decimal place: ``"0.0913"`` carries
            four-decimal precision, half-unit 5e-5; ``"0.091"`` carries
            three, half-unit 5e-4. A string with more than fifteen
            significant digits is a printed float and gets
            ``rounding_known`` false.

        Raises
        ------
        ValueError
            When the string is empty, is in scientific notation (the
            message points at :meth:`from_compact_length` and
            :meth:`from_ome_xml_string`), or is not a finite decimal.
        """

        return cls(
            half_unit_absolute_um_per_px=_decimal_string_half_unit(value_str),
            derivation="decimal_string",
            rounding_known=not _is_printed_float(value_str),
        )

    @classmethod
    def from_compact_length(
        cls,
        length_str: str,
        n_elements: int,
    ) -> SourceEncodingPrecision:
        """Precision of a Leica compact ``Length`` and ``NumberOfElements`` pair.

        Parameters
        ----------
        length_str : str
            The encoded value of the ``Length`` attribute. Leica's compact
            form gives this in meters, typically as a scientific-notation
            string like ``"2.218776e-04"``.
        n_elements : int
            The pixel count along the same axis.

        Returns
        -------
        SourceEncodingPrecision
            The pixel size is ``Length / (n_elements - 1)``, so the
            half-unit is the encoded Length's half-unit divided by
            ``n_elements - 1`` and converted from m to µm.

        Raises
        ------
        ValueError
            For fewer than two elements, which define no pixel pitch, and
            for an empty or unparseable length string.
        """

        return cls(
            half_unit_absolute_um_per_px=_leica_length_half_unit(
                length_str, n_elements, length_unit_in_um=1.0e6
            ),
            derivation="compact_length",
        )

    @classmethod
    def from_verbose_length(
        cls,
        length_str: str,
        n_elements: int,
    ) -> SourceEncodingPrecision:
        """Precision of a Leica verbose ``Length`` and ``NumberOfElements`` pair.

        Parameters
        ----------
        length_str : str
            The encoded value of the ``Length`` attribute of a verbose
            ``DimensionDescription``, which is in micrometers and written
            as a plain decimal like ``"221.88"``.
        n_elements : int
            The pixel count along the same axis.

        Returns
        -------
        SourceEncodingPrecision
            As in the compact form the pixel size is
            ``Length / (n_elements - 1)``, so the half-unit is the encoded
            Length's half-unit divided by ``n_elements - 1``:
            ``0.005 / 2431`` = 2.06e-06 µm/px for ``"221.88"`` over 2432
            pixels, about 240 times finer than the three-decimal ``Voxel``
            (5e-04 µm/px) written in the same element.

        Raises
        ------
        ValueError
            For fewer than two elements, which define no pixel pitch, and
            for an empty or unparseable length string.
        """

        return cls(
            half_unit_absolute_um_per_px=_leica_length_half_unit(
                length_str, n_elements, length_unit_in_um=1.0
            ),
            derivation="verbose_length",
        )

    @classmethod
    def from_tiff_rational(
        cls,
        num: int,
        denom: int,
        *,
        decoded_value_um_per_px: float | None = None,
    ) -> SourceEncodingPrecision:
        """Precision of a TIFF baseline rational tag.

        Parameters
        ----------
        num, denom : int
            The ``XResolution`` (or ``YResolution``) rational as stored.
        decoded_value_um_per_px : float | None
            The µm/px value the caller has already computed from the
            rational under the file's ``ResolutionUnit`` (centimeter or
            inch). When omitted, pixels per centimeter is assumed
            (``denom / num * 1e4``), which is the corpus's universal
            ResolutionUnit. Pass the decoded value explicitly when reading
            inch-resolution TIFFs (``decoded = 25400 / x_res``) so the ulp
            is computed at the right reference scale rather than 2.54× off.

        Returns
        -------
        SourceEncodingPrecision
            ``derivation`` ``"tiff_rational"``; ``rounding_known`` true
            only for a saturated tag (see Notes).

        Raises
        ------
        ValueError
            When ``num`` or ``denom`` is not positive, or the decoded value
            is not a positive finite number.

        Notes
        -----
        A baseline ``XResolution`` rational ``(num, denom)`` is two
        unsigned 32-bit integers, and how finely it resolves a pixel size
        depends on how the writer chose them.

        *Saturated numerator, 2**32 - 1.* The writer scaled
        the fraction to the largest numerator and rounded the denominator
        to an integer, so the denominator alone carries the value and
        neighbouring representable resolutions are one denominator unit
        apart. The pixel size is proportional to ``denom / num``, so half
        a denominator unit is ``decoded * 0.5 / denom`` in µm/px: 1.16e-06
        µm/px for a tag in pixels per centimetre, whatever the pixel
        size. Leica LAS X writes its tags this way: on a 63x widefield
        field the sidecar's ``Length`` implies denominators of 39200.21
        (X) and 39200.26 (Y), and the file holds 39200 for both.
        A sidecar pixel size agrees with its tag when the difference
        falls within the sum of their encoding half-units.

        A saturated tag stored in lowest terms is the same case. A writer
        that reduces fractions (tifffile does) turns ``4294967295/39200``
        into ``858993459/7840``, the same number with the same rounding
        behind it, so the tag is read as the saturated fraction it reduces
        from and gets the same half-unit. :func:`saturated_tiff_denominator`
        states which reduced fractions are recognised and why.

        *Any other rational.* Nothing in the two integers says which one
        the writer rounded, so the rounding is unknown: the half-unit is
        half the f64 ulp of the decoded value and ``rounding_known`` is
        false, which keeps such a tag from being ranked finer than a
        source that does state its rounding.
        """

        if num <= 0 or denom <= 0:
            raise ValueError(
                "TIFF rational tag components must be positive integers, "
                f"got ({num!r}, {denom!r})"
            )
        if decoded_value_um_per_px is None:
            decoded_value_um_per_px = float(denom) / float(num) * 1.0e4
        if (
            not math.isfinite(decoded_value_um_per_px)
            or decoded_value_um_per_px <= 0
        ):
            raise ValueError(
                "decoded_value_um_per_px must be a positive finite number, "
                f"got {decoded_value_um_per_px!r}"
            )
        rounded_denominator = saturated_tiff_denominator(num, denom)
        if rounded_denominator is not None:
            half_unit = decoded_value_um_per_px * 0.5 / rounded_denominator
        else:
            half_unit = math.ulp(decoded_value_um_per_px) / 2.0
        if half_unit <= 0:
            # For a value small enough that its ulp is the smallest
            # subnormal f64 (5e-324), half of that ulp rounds to zero;
            # the smallest positive subnormal is used instead.
            half_unit = math.ulp(0.0)
        return cls(
            half_unit_absolute_um_per_px=half_unit,
            derivation="tiff_rational",
            rounding_known=rounded_denominator is not None,
        )

    @classmethod
    def from_imagej_rational(
        cls,
        num: int,
        denom: int,
        *,
        decoded_value_um_per_px: float,
    ) -> SourceEncodingPrecision:
        """Precision of a resolution tag in a TIFF that carries an ImageJ block.

        Parameters
        ----------
        num, denom : int
            The resolution rational as stored.
        decoded_value_um_per_px : float
            The pixel size the caller computed from the rational and the
            unit named in the ImageJ block.

        Returns
        -------
        SourceEncodingPrecision
            For a tag in ImageJ's form, ``derivation`` ``"imagej_rational"``
            with half-unit ``decoded / num`` (``num`` restored to its
            truncated, unreduced value); for any other tag, the result of
            :meth:`from_tiff_rational`.

        Raises
        ------
        ValueError
            When ``num`` or ``denom`` is not positive, or the decoded value
            is not a positive finite number.

        Notes
        -----
        ImageJ forms the rational by truncation, not rounding
        (``TiffEncoder.writeScale`` in ``ij/io/TiffEncoder.java``): the
        numerator is ``(int)(resolution * scale)`` and the denominator
        ``scale``, with the resolution in pixels per unit of length. The
        true resolution therefore lies between the stored numerator and
        the next one up, and the true pixel size between the decoded value
        and ``num / (num + 1)`` of it. The half-unit is that whole step,
        ``decoded / num``: the error is one-sided, so a symmetric bound has
        to span all of it. For a 0.0913 um/px image stored as
        ``10952902/1000000`` it is 8.3e-09 um/px.

        :func:`imagej_truncated_numerator` states which tags are
        recognised as ImageJ's. Any other is treated as
        :meth:`from_tiff_rational` treats it: a tag written by other
        software does not show how it was rounded.
        """

        if num <= 0 or denom <= 0:
            raise ValueError(
                "TIFF rational tag components must be positive integers, "
                f"got ({num!r}, {denom!r})"
            )
        if (
            not math.isfinite(decoded_value_um_per_px)
            or decoded_value_um_per_px <= 0
        ):
            raise ValueError(
                "decoded_value_um_per_px must be a positive finite number, "
                f"got {decoded_value_um_per_px!r}"
            )
        scaled_numerator = imagej_truncated_numerator(num, denom)
        if scaled_numerator is None:
            return cls.from_tiff_rational(
                num, denom, decoded_value_um_per_px=decoded_value_um_per_px
            )
        return cls(
            half_unit_absolute_um_per_px=decoded_value_um_per_px / scaled_numerator,
            derivation="imagej_rational",
        )

    @classmethod
    def from_ome_xml_string(
        cls,
        value_str: str,
        *,
        unit: str = "µm",
    ) -> SourceEncodingPrecision:
        """Precision of an OME-XML ``PhysicalSizeX`` value: a printed float.

        Parameters
        ----------
        value_str : str
            The attribute value as written, a plain decimal or scientific
            notation.
        unit : str
            The OME unit of the value, ``µm`` by default; one of the keys
            of the module's OME unit table after stripping whitespace.

        Returns
        -------
        SourceEncodingPrecision
            Half-unit is half the float spacing of the value converted to
            µm, and ``rounding_known`` is false, whatever the number of
            digits written. A short string such as ``"0.1"`` is not read
            as stated to one decimal place.

        Raises
        ------
        ValueError
            When the unit is not recognised, or the string is empty,
            unparseable, or not a positive finite length.

        Notes
        -----
        A value's half-unit is a rounding allowance, and it is given
        only to a source whose writer rounds to the digits it prints. An
        OME value is not such a source:

        * The OME schema (``ome.xsd``, 2016-06) types ``PhysicalSizeX`` as
          ``PositiveFloat``, a restriction of ``xsd:float``. The attribute
          holds a number and a unit and states no precision.
        * The OME model library that Bio-Formats writes through serialises
          a length as ``value().toString()`` of a Java ``Double``
          (ome-model, ``xsd-fu/templates/java/OMEXMLModelObject.template``).
          ``Double.toString`` prints the shortest decimal that reads back
          as the same double (Java SE API, ``java.lang.Double``), so
          ``"0.1"`` there is the double nearest 0.1, not a value rounded
          to one decimal. Bio-Formats computes the pixel size it stores as
          a double without rounding it (``LIFReader``: the sidecar's
          ``Length`` divided by ``NumberOfElements - 1``).
        * tifffile writes the attribute as ``str()`` of the float it was
          given, which in Python is likewise the shortest round-trip
          decimal.

        The float a writer prints can still be a number a person typed
        and rounded (this program writes a typed 0.0913 as ``"0.0913"``),
        and the file cannot say which it is. Treating the value as exact
        makes any disagreement with another source a conflict a person
        settles. Treating it as rounded to its last digit would let a
        finer record beside the image (``sample_metadata.yaml`` stating
        0.0913 or 0.14 beside an OME value of 0.1, which a one-decimal
        half-unit of 0.05 counts as agreeing) replace the image's own
        value without a word.
        """

        normalized_unit = unit.strip()
        if normalized_unit not in _OME_UNIT_TO_UM:
            raise ValueError(
                f"unsupported OME-XML PhysicalSize unit {unit!r}; "
                f"recognized: {sorted(_OME_UNIT_TO_UM)}"
            )
        scale_to_um = _OME_UNIT_TO_UM[normalized_unit]
        # A plain decimal or scientific notation, as either writer prints it.
        stripped = value_str.strip()
        if not stripped:
            raise ValueError("OME-XML PhysicalSize string is empty")
        try:
            parsed = Decimal(stripped)
        except InvalidOperation as err:
            raise ValueError(
                f"could not parse OME-XML PhysicalSize string {value_str!r}"
            ) from err
        value_um = float(parsed) * scale_to_um
        if not math.isfinite(value_um) or value_um <= 0:
            raise ValueError(
                f"OME-XML PhysicalSize string {value_str!r} is not a positive length"
            )
        return cls(
            half_unit_absolute_um_per_px=math.ulp(value_um) / 2.0,
            derivation="ome_xml_string",
            rounding_known=False,
        )

    @classmethod
    def from_keyence_fov_nm(cls, pixel_count: int) -> SourceEncodingPrecision:
        """Precision of a Keyence FOV-in-nm / pixel-count pixel size.

        Parameters
        ----------
        pixel_count : int
            Pixel count of the captured frame along the axis.

        Returns
        -------
        SourceEncodingPrecision
            Half-unit ``0.5 / pixel_count / 1000`` µm/px.

        Raises
        ------
        ValueError
            When ``pixel_count`` is not positive.

        Notes
        -----
        A Keyence BZ-X TIFF records the physical field-of-view as an
        integer number of nanometers (``System.Int32``) and the captured
        frame as an integer pixel count. Pixel size is
        ``fov_nm / pixel_count / 1000`` µm/px, so the fov field's integer
        quantum (1 nm, half-unit 0.5 nm) maps to a µm/px half-unit of
        ``0.5 / pixel_count / 1000``. The half-unit depends only on the
        pixel count, not on the fov value, because the µm/px-per-nm
        scale factor is ``1 / pixel_count / 1000``.

        This is the only precision term the parse-only Keyence path
        carries: there is no lens-table lookup whose tabulation error
        would otherwise dominate.
        """

        if pixel_count <= 0:
            raise ValueError(
                f"pixel_count must be a positive integer, got {pixel_count!r}"
            )
        return cls(
            half_unit_absolute_um_per_px=0.5 / pixel_count / 1000.0,
            derivation="keyence_nm",
        )


def agree_within_half_units(
    value_a: float,
    half_unit_a: float,
    value_b: float,
    half_unit_b: float,
) -> bool:
    """Whether two encoded values can be roundings of one true value.

    Parameters
    ----------
    value_a, value_b : float
        The two decoded values.
    half_unit_a, half_unit_b : float
        Their half-units, in the same unit as the values.

    Returns
    -------
    bool
        True when the values differ by no more than the sum of their
        half-units plus four ulps of the larger magnitude.

    Notes
    -----
    The bound is inclusive: two decimals one last digit apart, or two
    resolution tags one denominator step apart, differ by exactly that
    sum, and float arithmetic puts the computed difference a few units in
    the last place above or below it. The comparison therefore allows four
    ulps of the larger value. A decoded value carries up to about one and
    a half ulps of rounding (a tag's pixel size is a quotient of a
    quotient), the subtraction rounds once more, and the half-units add
    less than that again. The total stays under four ulps. Across adjacent
    saturated tags and adjacent decimals the largest observed excess is
    2.3 ulps.
    """

    allowance = 4.0 * math.ulp(max(abs(value_a), abs(value_b)))
    return abs(value_a - value_b) <= half_unit_a + half_unit_b + allowance


def precision_rank(precision: SourceEncodingPrecision) -> tuple[int, float]:
    """Sort key that orders precisions from finest to coarsest.

    Parameters
    ----------
    precision : SourceEncodingPrecision
        The precision to rank.

    Returns
    -------
    tuple[int, float]
        ``(0, half_unit)`` for known rounding and ``(1, 0.0)`` for unknown:
        a source whose rounding is known comes before one whose rounding
        is not; among sources of known rounding the smaller half-unit comes
        first. Sources of unknown rounding all rank alike, because the
        float quantum they carry says nothing about how well the value was
        known.
    """

    if precision.rounding_known:
        return (0, precision.half_unit_absolute_um_per_px)
    return (1, 0.0)


# The literal ``pixel_size_um`` token in a YAML document's raw text, anchored
# at a line start. PyYAML parses ``0.0500`` to the float ``0.05``, whose
# ``repr`` is ``"0.05"``; deriving precision from that repr would widen the
# half-unit from 5e-5 to 5e-3 um/px and over-loosen cross-source agreement, so
# the numeric portion is captured verbatim instead.
_YAML_PIXEL_SIZE_TOKEN_RE: re.Pattern[str] = re.compile(
    r"^pixel_size_um\s*:\s*([0-9eE.+-]+)\s*$",
    re.MULTILINE,
)


def yaml_pixel_size_source_token(value: object, raw_text: str) -> str | None:
    """Return the ``pixel_size_um`` token as written in a YAML document.

    Parameters
    ----------
    value : object
        What the YAML parser produced for the key.
    raw_text : str
        The document it parsed.

    Returns
    -------
    str | None
        A value authored as a YAML string (``"0.0500"``) survives parsing
        and is returned stripped (``None`` if empty); any other value is
        recovered from the first top-level ``pixel_size_um:`` line of the
        raw text, so trailing zeros, which carry the author's precision
        claim, are kept. ``None`` for an integer or boolean, which carries
        no decimal-place precision, and when the raw text holds no plain
        numeric token; callers refuse both.
    """

    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (int, bool)):
        return None
    match = _YAML_PIXEL_SIZE_TOKEN_RE.search(raw_text)
    if match is None:
        return None
    return match.group(1)


__all__ = [
    "SourceEncodingPrecision",
    "agree_within_half_units",
    "imagej_truncated_numerator",
    "precision_rank",
    "saturated_tiff_denominator",
    "yaml_pixel_size_source_token",
]
