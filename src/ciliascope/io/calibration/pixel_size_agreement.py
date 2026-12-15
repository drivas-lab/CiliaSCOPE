"""Inter-channel pixel-size agreement gate.

Compares every channel's ``(calibration, precision)`` probe against channel 0 using
the sum of their encoding half-units, raising on partial calibration or disagreement
past the pair tolerance.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    PixelSizeCalibration,
    read_out_of_range_tiff_pixel_size,
)
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_states,
    pixel_size_value_text,
)
from ciliascope.io.calibration.source_encoding_precision import (
    SourceEncodingPrecision,
    agree_within_half_units,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode

ProbePair = tuple[PixelSizeCalibration, SourceEncodingPrecision]


class ChannelsPartlyStatePixelSize(ValueError):
    """``ValueError`` raised when only some channel files state a usable pixel size.
    ``stated`` maps source to µm/px for channels that do.
    """

    def __init__(self, message: str, stated: Mapping[str, float]) -> None:
        super().__init__(message)
        self.stated: Mapping[str, float] = dict(stated)


def channels_stated_values(
    statements: Iterable[PixelSizeCalibration | None],
) -> dict[str, float]:
    """Collect ``{source: pixel_size_um}`` across channel calibrations in channel order,
    keeping the first channel's value per source.
    """

    stated: dict[str, float] = {}
    for calibration in statements:
        if calibration is not None:
            stated.setdefault(str(calibration.source), float(calibration.pixel_size_um))
    return stated


def _channels_disagree_sentence(
    first_path: Path,
    first: PixelSizeCalibration,
    other_path: Path,
    other: PixelSizeCalibration,
) -> str:
    """Format an inter-channel pixel-size disagreement sentence in µm/px, expanding
    beyond six significant digits if needed to distinguish the two values.
    """

    first_text = pixel_size_value_text(first.pixel_size_um)
    other_text = pixel_size_value_text(other.pixel_size_um)
    digits = 7
    while first_text == other_text and digits <= 17:
        first_text = f"{float(first.pixel_size_um):.{digits}g}"
        other_text = f"{float(other.pixel_size_um):.{digits}g}"
        digits += 1
    return (
        f"{first_path.name} and {other_path.name}, channels of one image, state "
        f"different pixel sizes: the {pixel_size_source_states(first.source)} "
        f"{first_text} µm/px for {first_path.name} and the "
        f"{pixel_size_source_states(other.source)} {other_text} µm/px for "
        f"{other_path.name}, further apart than the rounding of either allows."
    )


def channel_without_usable_pixel_size(path: Path) -> str:
    """Describe an uncalibrated channel file as ``"<name> states none"`` or report its
    out-of-range TIFF pixel size (µm/px) when present.
    """

    try:
        stated = read_out_of_range_tiff_pixel_size(path)
    except (OSError, ValueError):
        stated = None
    if stated is None:
        return f"{path.name} states none"
    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    return (
        f"the {pixel_size_source_states(stated.source)} "
        f"{pixel_size_value_text(stated.pixel_size_um)} µm/px for {path.name}, "
        f"outside the accepted {low:g} to {high:g} µm/px"
    )


ChannelProbe = tuple[Path, ProbePair | None]


def resolve_reference_calibration(
    probes: list[ChannelProbe],
) -> PixelSizeCalibration | None:
    """Return channel 0's calibration when all channels agree within summed half-units,
    or ``None`` if no channel is calibrated.

    Raises ``ChannelsPartlyStatePixelSize`` when only some channels have a usable
    pixel size, and ``CiliaScopeError`` (``INTRA_CHANNEL_CALIBRATION_DISAGREEMENT``)
    when any channel disagrees with channel 0 past ``ref_half_unit + ch_half_unit``.
    """

    missing = [path for path, probe in probes if probe is None]
    if missing and len(missing) < len(probes):
        stated = "; ".join(channel_without_usable_pixel_size(path) for path in missing)
        raise ChannelsPartlyStatePixelSize(
            "Only some channel files of this image state a usable pixel "
            f"size: {stated}. Correct the pixel-size metadata of the channel "
            "files and load them again.",
            channels_stated_values(probe[0] for _path, probe in probes if probe is not None),
        )
    if missing:
        return None

    reference_path, reference_probe = probes[0]
    assert reference_probe is not None
    reference, reference_precision = reference_probe
    for path, probe in probes[1:]:
        assert probe is not None
        cal, precision = probe
        pair_tolerance = (
            reference_precision.half_unit_absolute_um_per_px
            + precision.half_unit_absolute_um_per_px
        )
        if not agree_within_half_units(
            cal.pixel_size_um,
            precision.half_unit_absolute_um_per_px,
            reference.pixel_size_um,
            reference_precision.half_unit_absolute_um_per_px,
        ):
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT,
                message=_channels_disagree_sentence(
                    reference_path, reference, path, cal
                ),
                context={
                    "channels": [
                        {
                            "path": str(reference_path),
                            "pixel_size_um": reference.pixel_size_um,
                            "source": str(reference.source),
                        },
                        {
                            "path": str(path),
                            "pixel_size_um": cal.pixel_size_um,
                            "source": str(cal.source),
                        },
                    ],
                    "pair_tolerance_absolute_um_per_px": pair_tolerance,
                },
            )
    return reference
