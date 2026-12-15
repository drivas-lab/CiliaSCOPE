"""Integer scalar validation for labelled-image intensity measurements."""

import operator

import numpy as np


def bounded_integer(value, name: str, minimum: int, maximum: int) -> int:
    """Require the integer protocol and a representable value, excluding booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a boolean")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}], got {result}")
    return result
