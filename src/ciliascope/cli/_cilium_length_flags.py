"""The two command-line flags that set the cilium length span of a run.

``ciliascope infer`` and the ``predict`` and ``run`` sub-verbs of
``ciliascope batch`` take the same pair, so a run from the command line can be
held to the same span a person sets in Find objects. Without either flag the
span is the documented 0 to 10 µm.
"""

from __future__ import annotations

import argparse
import math

from ciliascope.contracts.cilium_detection_bounds import (
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
    CiliumLengthBounds,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode

MIN_CILIUM_LENGTH_FLAG = "--min-cilium-length-um"
MAX_CILIUM_LENGTH_FLAG = "--max-cilium-length-um"

MIN_CILIUM_LENGTH_DESCRIPTION = (
    "Shortest traced centerline, in micrometres, a found cilium may have and "
    f"be kept; {MINIMUM_CILIUM_LENGTH_UM:g} without the flag. Zero or more; "
    "zero keeps every detection however short. Compared against the raw "
    "skeleton chord length, before nuclei are matched to cilia."
)
MAX_CILIUM_LENGTH_DESCRIPTION = (
    "Longest traced centerline, in micrometres, a found cilium may have and "
    f"be kept; {MAXIMUM_CILIUM_LENGTH_UM:g} without the flag. Must exceed the "
    "minimum. A detection is removed only when its true length must exceed "
    "this, allowing for the most a pixel-stepped chord overstates a length."
)


def add_cilium_length_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the two flags to ``parser``; both default to unset."""

    parser.add_argument(
        MIN_CILIUM_LENGTH_FLAG,
        dest="min_cilium_length_um",
        type=float,
        default=None,
        help=MIN_CILIUM_LENGTH_DESCRIPTION,
    )
    parser.add_argument(
        MAX_CILIUM_LENGTH_FLAG,
        dest="max_cilium_length_um",
        type=float,
        default=None,
        help=MAX_CILIUM_LENGTH_DESCRIPTION,
    )


def cilium_length_bounds_from_args(args: argparse.Namespace) -> CiliumLengthBounds:
    """The span the two flags state, each unset one at its documented default.

    A value that is not finite, a negative minimum, or a maximum at or under
    the minimum is refused as an invalid argument naming the flag, before any
    model is started.
    """

    minimum = args.min_cilium_length_um
    maximum = args.max_cilium_length_um
    for flag, value in ((MIN_CILIUM_LENGTH_FLAG, minimum), (MAX_CILIUM_LENGTH_FLAG, maximum)):
        if value is not None and not math.isfinite(value):
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"{flag} must be a finite length in µm, not {value}.",
                context={"flag": flag, "value": value},
            )
    minimum = MINIMUM_CILIUM_LENGTH_UM if minimum is None else float(minimum)
    maximum = MAXIMUM_CILIUM_LENGTH_UM if maximum is None else float(maximum)
    if minimum < 0.0:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{MIN_CILIUM_LENGTH_FLAG} must be zero or more, not {minimum:g}.",
            context={"flag": MIN_CILIUM_LENGTH_FLAG, "value": minimum},
        )
    if maximum <= minimum:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"{MAX_CILIUM_LENGTH_FLAG} ({maximum:g} µm) must exceed "
                f"{MIN_CILIUM_LENGTH_FLAG} ({minimum:g} µm)."
            ),
            context={
                "flag": MAX_CILIUM_LENGTH_FLAG,
                "minimum_length_um": minimum,
                "maximum_length_um": maximum,
            },
        )
    return CiliumLengthBounds(minimum_length_um=minimum, maximum_length_um=maximum)


__all__ = [
    "MAX_CILIUM_LENGTH_DESCRIPTION",
    "MAX_CILIUM_LENGTH_FLAG",
    "MIN_CILIUM_LENGTH_DESCRIPTION",
    "MIN_CILIUM_LENGTH_FLAG",
    "add_cilium_length_arguments",
    "cilium_length_bounds_from_args",
]
