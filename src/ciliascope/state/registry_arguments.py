"""Argument checks shared by the annotation-state registries."""

from __future__ import annotations

from numbers import Integral
from typing import TypeVar

_T = TypeVar("_T")


def label_id(value: object, name: str) -> int:
    """Require a positive integer label. Reject booleans so ``True`` cannot select label 1."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} entries must be int, got {type(value).__name__}")
    coerced = int(value)
    if coerced < 1:
        raise ValueError(f"{name} entries must be >= 1, got {coerced}")
    return coerced


def instance_of(value: object, cls: type[_T], name: str) -> _T:
    """Return ``value`` unchanged or raise ``TypeError`` naming the argument."""

    if not isinstance(value, cls):
        raise TypeError(f"{name} must be {cls.__name__}, got {type(value).__name__}")
    return value
