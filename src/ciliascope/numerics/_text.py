"""Formatting of float values inside error messages."""

from __future__ import annotations

import math


def float_text(value: float) -> str:
    """Shortest text of ``value`` with integral values printed without a decimal point.

    Parameters
    ----------
    value : float
        Value to format.

    Returns
    -------
    str
        ``0.0`` prints as ``0``, ``-0.0`` as ``-0``, ``3.0`` as ``3``,
        ``0.09`` as ``0.09``, NaN as ``NaN`` and infinities as ``inf`` /
        ``-inf``, so a message names the value a caller passed rather than a
        reformatted one. Integral values of magnitude ``1e16`` and above
        keep ``repr`` form.
    """
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value)) if value != 0.0 or math.copysign(1.0, value) > 0 else "-0"
    return repr(value)
