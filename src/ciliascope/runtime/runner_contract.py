"""Registration contract and registry for inference runners, with fallback peak-memory
estimation.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from inspect import signature
from typing import Protocol

import numpy as np

from ciliascope.runtime.safety_policy import estimate_peak_memory_default


class InferenceRunner(Protocol):
    """Protocol for inference runners exposing ``source_model_id`` and ``run(*images,
    pixel_size_um=...)``. Persistent runners declaring
    ``supports_cooperative_cancel=True`` also receive a harness-reserved
    ``cancel_check`` callable that raises on cancellation. Non-cooperative runners
    are terminated via process-tree cleanup instead.
    """

    @property
    def source_model_id(self) -> str: ...

    def run(self, *images: np.ndarray, pixel_size_um: float) -> np.ndarray: ...


# Estimators receive a tuple of input shapes (one per declared input)
# and one dtype, taken as common to all of the runner's inputs (the
# harness passes the first input's dtype).
@dataclass(frozen=True)
class InferenceEstimateContext:
    """Per-request context (positive finite ``pixel_size_um`` in µm/px, ``extra_env``,
    ``runner_kwargs``, optional non-negative ``object_count_hint``, and
    ``device_kind``) passed to memory estimators.
    """

    pixel_size_um: float
    extra_env: dict[str, str] = field(default_factory=dict)
    runner_kwargs: dict[str, object] = field(default_factory=dict)
    object_count_hint: int | None = None
    device_kind: str | None = None

    def __post_init__(self) -> None:
        pixel_size = float(self.pixel_size_um)
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError("pixel_size_um must be a positive finite value")
        if self.object_count_hint is not None:
            if isinstance(self.object_count_hint, bool) or self.object_count_hint < 0:
                raise ValueError("object_count_hint must be a non-negative integer")
        object.__setattr__(self, "pixel_size_um", pixel_size)
        object.__setattr__(self, "extra_env", dict(self.extra_env))
        object.__setattr__(self, "runner_kwargs", dict(self.runner_kwargs))


PeakMemoryEstimator = Callable[..., int]
RunnerAvailabilityCheck = Callable[[], str | None]


@dataclass(frozen=True)
class InferenceRunnerSpec:
    """One registered inference runner's contract."""

    runner_id: str
    factory: Callable[[], InferenceRunner]
    # The name user-facing messages use for the runner ("Cellpose-SAM");
    # ``None`` means the runner id itself is shown.
    display_name: str | None = None
    requires: tuple[str, ...] = ()
    requires_accelerator: bool = False
    supports_accelerator: bool = False
    input_arity: int = 1
    # Optional upper bound when a runner accepts trailing optional image inputs
    # (for example a 3-slot cilium model that runs on 2 images by default or 3
    # images when a secondary cilium stain is also supplied). ``None`` means the
    # runner requires exactly ``input_arity`` images.
    max_input_arity: int | None = None
    # Which object the runner segments, in the same vocabulary the model
    # profiles use: "cilium", "nucleus", or ``None`` for a runner that has
    # not declared one. The harness reads it to decide whether a rule that
    # is specific to one object applies to this runner's output; the
    # cilium detection bounds are one such rule. A runner that
    # declares nothing gets no object-specific rule applied and no record
    # saying one was: the absence stays an absence, rather than being
    # filled in from a guess at what the runner's name implies.
    target_role: str | None = None
    availability_checks: tuple[RunnerAvailabilityCheck, ...] = ()
    consumes_nucleus_diameter: bool = False
    supports_persistent_worker: bool = False
    supports_cooperative_cancel: bool = False
    # Tuples of keys whose values change which model the warm worker
    # should hold. ``model_identity_extra_env_keys`` lists environment
    # variables threaded through ``extra_env`` (typically the role-keyed
    # profile-id vars like ``CILIASCOPE_NUCLEUS_PROFILE_ID``);
    # ``model_identity_request_kwargs`` lists ``runner_kwargs`` whose
    # value changes weight identity. Anything not listed here is
    # excluded from the warm-worker key, so debug toggles, per-image
    # parameters, and other incidental kwargs do not churn workers.
    # A runner that opts in with both tuples empty maps every request
    # to the same warm worker regardless of overlay.
    model_identity_extra_env_keys: tuple[str, ...] = ()
    model_identity_request_kwargs: tuple[str, ...] = ()
    _estimate_peak_memory: PeakMemoryEstimator | None = field(default=None)

    def estimate_peak_memory(
        self,
        image_shapes: tuple[tuple[int, ...], ...],
        dtype: np.dtype,
        *,
        context: InferenceEstimateContext | None = None,
    ) -> int:
        """Estimate peak bytes, supplying request context when the runner accepts it."""

        estimator = self._estimate_peak_memory
        if estimator is None:
            return estimate_peak_memory_default(image_shapes, dtype)
        if context is not None:
            try:
                signature(estimator).bind(image_shapes, dtype, context=context)
            except TypeError:
                pass
            else:
                return int(estimator(image_shapes, dtype, context=context))
        return int(estimator(image_shapes, dtype))


_RUNNER_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# The object a runner segments. The same two words the model profiles use,
# so a runner's declaration and the profile that selects it speak one
# vocabulary rather than two.
TARGET_ROLES = frozenset({"cilium", "nucleus"})

_REGISTRY: dict[str, InferenceRunnerSpec] = {}
_BUILTINS_SCANNED = False
_BUILTIN_SCAN_DISABLED_FOR_TESTS = False


def register_inference_runner(
    *,
    runner_id: str,
    factory: Callable[[], InferenceRunner],
    display_name: str | None = None,
    requires: tuple[str, ...] = (),
    requires_accelerator: bool = False,
    supports_accelerator: bool = False,
    input_arity: int = 1,
    max_input_arity: int | None = None,
    target_role: str | None = None,
    availability_checks: tuple[RunnerAvailabilityCheck, ...] = (),
    consumes_nucleus_diameter: bool = False,
    supports_persistent_worker: bool = False,
    supports_cooperative_cancel: bool = False,
    model_identity_extra_env_keys: tuple[str, ...] = (),
    model_identity_request_kwargs: tuple[str, ...] = (),
    estimate_peak_memory: PeakMemoryEstimator | None = None,
) -> None:
    """Register an ``InferenceRunnerSpec`` under lowercase kebab-case ``runner_id``.
    Sets ``supports_accelerator`` whenever ``requires_accelerator`` is true. It
    raises ``ValueError`` on invalid/duplicate ``runner_id``, invalid ``input_arity``
    / ``max_input_arity``, or unknown ``target_role`` (must be ``"cilium"``,
    ``"nucleus"``, or ``None``).
    """

    if not isinstance(runner_id, str) or _RUNNER_ID_PATTERN.fullmatch(runner_id) is None:
        raise ValueError(
            f"invalid runner_id {runner_id!r}; must be lowercase kebab-case"
        )
    if isinstance(input_arity, bool) or not isinstance(input_arity, int) or input_arity < 1:
        raise ValueError(
            f"input_arity must be a positive integer; got {input_arity!r}"
        )
    if max_input_arity is not None:
        if (
            isinstance(max_input_arity, bool)
            or not isinstance(max_input_arity, int)
            or max_input_arity < input_arity
        ):
            raise ValueError(
                f"max_input_arity must be an integer >= input_arity ({input_arity}); "
                f"got {max_input_arity!r}"
            )
    if target_role is not None and target_role not in TARGET_ROLES:
        raise ValueError(
            f"target_role must be one of {sorted(TARGET_ROLES)} or None; "
            f"got {target_role!r}"
        )
    if runner_id in _REGISTRY:
        raise ValueError(f"runner {runner_id!r} is already registered")
    _REGISTRY[runner_id] = InferenceRunnerSpec(
        runner_id=runner_id,
        factory=factory,
        display_name=display_name,
        requires=requires,
        requires_accelerator=requires_accelerator,
        supports_accelerator=bool(supports_accelerator or requires_accelerator),
        input_arity=input_arity,
        max_input_arity=max_input_arity,
        target_role=target_role,
        availability_checks=availability_checks,
        consumes_nucleus_diameter=bool(consumes_nucleus_diameter),
        supports_persistent_worker=bool(supports_persistent_worker),
        supports_cooperative_cancel=bool(supports_cooperative_cancel),
        model_identity_extra_env_keys=tuple(model_identity_extra_env_keys),
        model_identity_request_kwargs=tuple(model_identity_request_kwargs),
        _estimate_peak_memory=estimate_peak_memory,
    )


def iter_inference_runners() -> tuple[InferenceRunnerSpec, ...]:
    """Return registered runner specs in registration order."""

    _scan_builtin_runners_once()
    return tuple(_REGISTRY.values())


def get_inference_runner(runner_id: str) -> InferenceRunnerSpec:
    """Look up a registered ``InferenceRunnerSpec`` by ``runner_id``, importing built-in
    runner modules first. Raises ``KeyError`` if absent.
    """

    _scan_builtin_runners_once()
    return _REGISTRY[runner_id]


def runner_display_name(runner_id: str) -> str:
    """Return a runner's ``display_name`` or fall back to ``runner_id`` without raising
    on lookup or import errors.
    """

    try:
        spec = get_inference_runner(runner_id)
    except Exception:
        return runner_id
    name = getattr(spec, "display_name", None)
    return name if isinstance(name, str) and name else runner_id


def runner_unavailable_reasons(spec: InferenceRunnerSpec) -> tuple[str, ...]:
    """Return non-empty reasons from a spec's availability checks."""

    reasons: list[str] = []
    missing_requirements = tuple(
        requirement
        for requirement in spec.requires
        if not _module_is_discoverable(requirement)
    )
    if missing_requirements:
        name = getattr(spec, "display_name", None) or spec.runner_id
        packages = ", ".join(missing_requirements)
        noun = "package" if len(missing_requirements) == 1 else "packages"
        reasons.append(
            f"{name} cannot run on this computer: the Python {noun} "
            f"{packages} it needs {'is' if noun == 'package' else 'are'} not installed."
        )
    for check in spec.availability_checks:
        reason = check()
        if reason is not None and str(reason).strip():
            reasons.append(str(reason).strip())
    return tuple(reasons)


def _module_is_discoverable(module_name: str) -> bool:
    if sys.modules.get(module_name) is not None:
        return True
    if module_name in sys.modules:
        return False
    try:
        return find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def clear_inference_registry() -> None:
    """Empty the registry and stop built-in runners from being imported into it.

    For tests that register only their own runners.
    """

    global _BUILTINS_SCANNED, _BUILTIN_SCAN_DISABLED_FOR_TESTS
    _REGISTRY.clear()
    _BUILTINS_SCANNED = True
    _BUILTIN_SCAN_DISABLED_FOR_TESTS = True


def _scan_builtin_runners_once() -> None:
    global _BUILTINS_SCANNED
    # The built-in list is read at first lookup rather than at import, so
    # importing this contract names no inference module.
    from ciliascope.inference.registry import BUILTIN_RUNNER_IDS, BUILTIN_RUNNER_MODULES

    if _BUILTIN_SCAN_DISABLED_FOR_TESTS:
        return
    if BUILTIN_RUNNER_IDS.issubset(_REGISTRY):
        _BUILTINS_SCANNED = True
        return
    for module_name in BUILTIN_RUNNER_MODULES:
        if module_name not in sys.modules:
            import_module(module_name)
    _BUILTINS_SCANNED = True


def spec_accepts_input_arity(spec: object, count: int) -> bool:
    """Whether ``spec`` accepts ``count`` input images."""

    minimum = int(getattr(spec, "input_arity"))
    raw_maximum = getattr(spec, "max_input_arity", None)
    maximum = minimum if raw_maximum is None else int(raw_maximum)
    return minimum <= count <= maximum


def spec_input_arity_error(runner_id: str, spec: object, count: int, *, noun: str = "image(s)") -> str:
    """Human-readable contract violation message for a wrong input image count."""

    minimum = int(getattr(spec, "input_arity"))
    raw_maximum = getattr(spec, "max_input_arity", None)
    if raw_maximum is None or int(raw_maximum) == minimum:
        return (
            f"runner {runner_id!r} declares input_arity={minimum} "
            f"but {count} {noun} were supplied"
        )
    return (
        f"runner {runner_id!r} accepts between {minimum} and {int(raw_maximum)} "
        f"input images (input_arity={minimum}..{int(raw_maximum)}), "
        f"but {count} {noun} were supplied"
    )


__all__ = [
    "InferenceRunner",
    "InferenceRunnerSpec",
    "PeakMemoryEstimator",
    "RunnerAvailabilityCheck",
    "clear_inference_registry",
    "get_inference_runner",
    "iter_inference_runners",
    "register_inference_runner",
    "runner_display_name",
    "runner_unavailable_reasons",
    "spec_accepts_input_arity",
    "spec_input_arity_error",
]
