"""Headless reconciliation of a user-supplied pixel size (µm/px) against image metadata.
Values agree when ``|tiff - supplied|`` is within the sum of their encoding
half-units (:func:`agree_within_half_units`). Disagreement returns ``None`` or raises
``PIXEL_SIZE_CONFLICT`` so no value is silently overridden.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from ciliascope.contracts.provenance import PixelSizeSource
from ciliascope.io.calibration.source_encoding_precision import (
    SourceEncodingPrecision,
    agree_within_half_units,
)


@dataclass(frozen=True)
class PixelSizeResolution:
    """Resolved pixel size (µm/px), provenance ``source``, ``cross_checked_sources``,
    ``drift_absolute_um_per_px`` (``|tiff - annotator|``), and
    ``cross_checked_stated_um_per_px``.
    """

    value: float
    source: PixelSizeSource
    cross_checked_sources: tuple[str, ...]
    drift_absolute_um_per_px: float
    cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)


def pixel_size_relative_drift(tiff_value: float, annotator_value: float) -> float:
    """Return relative drift ``|tiff_value - annotator_value| / |annotator_value|``, or
    ``inf`` when ``annotator_value == 0``.
    """

    drift_absolute = abs(tiff_value - annotator_value)
    if annotator_value != 0.0:
        return drift_absolute / abs(annotator_value)
    return float("inf")


def _plain_decimal_text(text: str) -> str:
    """Normalize a numeric token (including scientific notation) to plain decimal."""

    stripped = text.strip()
    parsed = Decimal(stripped)
    if not parsed.is_finite():
        raise ValueError(f"non-finite decimal token {text!r}")
    if "e" in stripped.lower():
        return format(parsed, "f")
    return stripped


def precision_for_stated_pixel_size(
    value: float,
    *,
    precision: SourceEncodingPrecision | None = None,
    text: str | None = None,
) -> SourceEncodingPrecision:
    """Derive :class:`SourceEncodingPrecision` from explicit ``precision``, else
    parseable ``text`` (expanding scientific notation), else shortest decimal of
    ``value``.

    Raises ``ValueError`` if falling back to a non-finite ``value``.
    """

    if precision is not None:
        return precision
    if text is not None and text.strip():
        try:
            return SourceEncodingPrecision.from_decimal_string(
                _plain_decimal_text(text)
            )
        except (InvalidOperation, ValueError):
            pass
    return SourceEncodingPrecision.from_decimal_string(
        format(Decimal(str(float(value))), "f")
    )


def resolve_pixel_size_agreement(
    tiff_value: float,
    tiff_source: str,
    annotator_value: float,
    annotator_source: str,
    *,
    tiff_precision: SourceEncodingPrecision | None = None,
    annotator_precision: SourceEncodingPrecision | None = None,
    tiff_text: str | None = None,
    annotator_text: str | None = None,
) -> PixelSizeResolution | None:
    """Return :class:`PixelSizeResolution` taking ``annotator_value`` (with
    ``tiff_source`` cross-checked) when both positive finite µm/px values agree
    within summed half-units, else ``None``.
    """

    if (
        not math.isfinite(tiff_value)
        or not math.isfinite(annotator_value)
        or tiff_value <= 0.0
        or annotator_value <= 0.0
    ):
        return None

    tiff_prec = precision_for_stated_pixel_size(
        tiff_value, precision=tiff_precision, text=tiff_text
    )
    annotator_prec = precision_for_stated_pixel_size(
        annotator_value, precision=annotator_precision, text=annotator_text
    )
    if agree_within_half_units(
        tiff_value,
        tiff_prec.half_unit_absolute_um_per_px,
        annotator_value,
        annotator_prec.half_unit_absolute_um_per_px,
    ):
        return PixelSizeResolution(
            value=annotator_value,
            source=annotator_source,  # type: ignore[arg-type]
            cross_checked_sources=(tiff_source,),
            drift_absolute_um_per_px=abs(tiff_value - annotator_value),
            cross_checked_stated_um_per_px={tiff_source: float(tiff_value)},
        )
    return None


def _stated_probe_from_result(
    probe_result,
) -> tuple[object, SourceEncodingPrecision | None] | None:
    """Return ``(calibration, encoding_precision)`` for the image's stated value, if any."""

    if probe_result.resolved is not None:
        resolved = probe_result.resolved
        precision = None
        for calibration, enc_precision in zip(
            probe_result.calibrations, probe_result.encoding_precisions
        ):
            if calibration == resolved:
                precision = enc_precision
                break
        return resolved, precision
    return None


def reconcile_supplied_pixel_size_with_image(
    *,
    image_path,
    supplied_value: float,
    supplied_text: str | None,
    explicit_source: str | None,
    resolve_file,
    use_image_hint: str,
) -> PixelSizeResolution:
    """Check the CLI pixel size (µm/px) against image metadata. Unusable or conflicting
    metadata leaves the supplied value unchecked. A disagreement with a usable value
    requires an explicit user_supplied override. Unreadable image errors propagate.
    """

    from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
    from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
    from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
    from ciliascope.io.calibration.pixel_size_calibration import UnreadableImageFile
    from ciliascope.io.calibration.pixel_size_source_words import (
        pixel_size_source_label,
        pixel_size_value_text,
    )

    try:
        probe_result = resolve_file((image_path,))
    except UnreadableImageFile:
        raise
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed):
        return PixelSizeResolution(
            value=supplied_value,
            source="user_supplied",
            cross_checked_sources=(),
            drift_absolute_um_per_px=0.0,
            cross_checked_stated_um_per_px={},
        )
    except CiliaScopeError as err:
        if err.code is CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
            return PixelSizeResolution(
                value=supplied_value,
                source="user_supplied",
                cross_checked_sources=(),
                drift_absolute_um_per_px=0.0,
                cross_checked_stated_um_per_px={},
            )
        raise

    stated = _stated_probe_from_result(probe_result)
    if stated is None:
        return PixelSizeResolution(
            value=supplied_value,
            source="user_supplied",
            cross_checked_sources=(),
            drift_absolute_um_per_px=0.0,
            cross_checked_stated_um_per_px={},
        )

    calibration, metadata_precision = stated
    metadata_um = float(calibration.pixel_size_um)
    metadata_source = str(calibration.source)

    agreement = resolve_pixel_size_agreement(
        tiff_value=metadata_um,
        tiff_source=metadata_source,
        annotator_value=supplied_value,
        annotator_source="user_supplied",
        tiff_precision=metadata_precision,
        annotator_text=supplied_text,
    )
    if agreement is not None:
        return agreement

    if explicit_source == "user_supplied":
        return PixelSizeResolution(
            value=supplied_value,
            source="user_supplied",
            cross_checked_sources=(metadata_source,),
            drift_absolute_um_per_px=abs(metadata_um - supplied_value),
            cross_checked_stated_um_per_px={metadata_source: metadata_um},
        )

    shown_supplied = (
        supplied_text.strip()
        if supplied_text is not None and supplied_text.strip()
        else pixel_size_value_text(supplied_value)
    )
    shown_metadata = pixel_size_value_text(metadata_um)
    source_label = pixel_size_source_label(metadata_source)
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT,
        message=(
            f"--pixel-size-um {shown_supplied} µm/px disagrees with {source_label} "
            f"({shown_metadata} µm/px) beyond stated precision; pass "
            f"--pixel-size-source user_supplied to use your value, {use_image_hint}."
        ),
        context={
            "flag": "--pixel-size-um",
            "image": str(image_path),
            "supplied_pixel_size_um": supplied_value,
            "metadata_pixel_size_um": metadata_um,
            "metadata_source": metadata_source,
        },
    )


__all__ = (
    "PixelSizeResolution",
    "pixel_size_relative_drift",
    "precision_for_stated_pixel_size",
    "reconcile_supplied_pixel_size_with_image",
    "resolve_pixel_size_agreement",
)
