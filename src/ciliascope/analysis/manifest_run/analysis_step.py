"""Registration of cohort analysis step kinds and dispatch of built steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from ciliascope.contracts.validators import require_present_text


@dataclass(frozen=True)
class AnalysisStep(ABC):
    """Base class for one declared cohort-analysis step.

    Attributes
    ----------
    step_id : str
        Identifier of the step within its manifest.
    """

    step_id: str

    @abstractmethod
    def run(self, context: Mapping[str, Any]) -> object:
        """Execute the step against an analysis context.

        Parameters
        ----------
        context : Mapping[str, Any]
            Values the run supplies to every step.

        Returns
        -------
        object
            The step's result.
        """


AnalysisStepType = TypeVar("AnalysisStepType", bound=type[AnalysisStep])
STEP_REGISTRY: dict[str, type[AnalysisStep]] = {}


def register(kind: str) -> Callable[[AnalysisStepType], AnalysisStepType]:
    """Register an AnalysisStep subclass under a manifest step kind.

    Parameters
    ----------
    kind : str
        Step kind a cohort manifest names; non-empty, without surrounding
        whitespace.

    Returns
    -------
    Callable[[AnalysisStepType], AnalysisStepType]
        Class decorator that records the class in ``STEP_REGISTRY`` and
        returns it unchanged. Registering the same class twice is allowed.

    Raises
    ------
    TypeError
        If `kind` is not a string, or the decorated object is not an
        ``AnalysisStep`` subclass.
    ValueError
        If `kind` is missing, empty or padded with whitespace, or a different
        class is already registered under it.
    """

    step_kind = _step_token(kind, "kind")

    def decorator(step_class: AnalysisStepType) -> AnalysisStepType:
        if not isinstance(step_class, type) or not issubclass(step_class, AnalysisStep):
            raise TypeError("registered class must be an AnalysisStep subclass")
        existing = STEP_REGISTRY.get(step_kind)
        if existing is not None and existing is not step_class:
            raise ValueError(f"analysis step kind {step_kind!r} is already registered")
        STEP_REGISTRY[step_kind] = step_class
        return step_class

    return decorator


def dispatch_analysis_step(
    step: AnalysisStep,
    context: Mapping[str, Any],
) -> object:
    """Execute one already-built analysis step.

    Parameters
    ----------
    step : AnalysisStep
        The step to run.
    context : Mapping[str, Any]
        Analysis context passed to ``step.run``.

    Returns
    -------
    object
        Whatever ``step.run`` returns.

    Raises
    ------
    TypeError
        If `step` is not an ``AnalysisStep`` or `context` is not a mapping.
    """

    if not isinstance(step, AnalysisStep):
        raise TypeError("step must be an AnalysisStep")
    if not isinstance(context, Mapping):
        raise TypeError("context must be a mapping")
    return step.run(context)


def _step_token(value: object, name: str) -> str:
    """A step kind: non-empty text with no surrounding whitespace.

    Steps are registered and matched by kind, so ``" comparison"`` and
    ``"comparison"`` must not name two different kinds.
    """

    text = require_present_text(value, name)
    if text != text.strip():
        raise ValueError(f"{name} must not contain leading or trailing whitespace")
    return text
