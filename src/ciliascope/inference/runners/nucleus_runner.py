"""Registry of nucleus-inference runners keyed by lowercase kebab-case ID.

Lazy-imports built-in runner modules on first lookup and checks optional dependencies
and host availability before exposing or instantiating a runner.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Literal, Protocol

import numpy as np

from ciliascope.runtime.devices import probe_device
from ciliascope.errors import NucleusRunnerNotInstalled, NucleusRunnerUnknown
from ciliascope.inference.registry import (
    BUILTIN_NUCLEUS_RUNNER_IDS,
    BUILTIN_NUCLEUS_RUNNER_MODULES,
)
from ciliascope.runtime.child_env import NUCLEUS_PROFILE_ID_ENV_VAR

NucleusRunnerAvailabilityCheck = Callable[[], str | None]
NucleusRunnerExecutionMode = Literal["in_process", "child_process"]


class NucleusInferenceRunner(Protocol):
    """Protocol implemented by annotator-side nucleus-inference runners."""

    @property
    def source_model_id(self) -> str:
        """Identifier recorded as inference provenance for new predictions."""

    def run(self, image: np.ndarray, *, pixel_size_um: float) -> np.ndarray:
        """Return a 2-D ``uint16`` instance mask for a 2-D grayscale image."""


def _nucleus_source_model_id_from_env_or(default: str) -> str:
    env_id = os.environ.get(NUCLEUS_PROFILE_ID_ENV_VAR, "").strip()
    if env_id:
        return env_id
    return default


DEFAULT_CHILD_PROCESS_TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class NucleusRunnerInfo:
    """Installed canonical nucleus runner metadata: ``runner_id``, ``requires``,
    ``requires_accelerator``, ``execution_mode``, and
    ``child_process_timeout_seconds`` (s).
    """

    runner_id: str
    requires: tuple[str, ...] = ()
    requires_accelerator: bool = False
    execution_mode: NucleusRunnerExecutionMode = "in_process"
    child_process_timeout_seconds: float = DEFAULT_CHILD_PROCESS_TIMEOUT_SECONDS


@dataclass(frozen=True)
class NucleusRunnerOption:
    """Display contract for a registered nucleus runner, runnable or blocked. Reports
    ``missing_requirements`` (missing modules, plus ``"cuda_or_mps"`` for in-process
    accelerator runners) and ``unavailable_reasons`` (evaluated only when
    ``missing_requirements`` is empty). ``available`` requires both to be empty.
    """

    runner_id: str
    requires: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    unavailable_reasons: tuple[str, ...] = ()
    execution_mode: NucleusRunnerExecutionMode = "in_process"
    child_process_timeout_seconds: float = DEFAULT_CHILD_PROCESS_TIMEOUT_SECONDS

    @property
    def installed(self) -> bool:
        return not self.missing_requirements

    @property
    def available(self) -> bool:
        return self.installed and not self.unavailable_reasons


@dataclass(frozen=True)
class _NucleusRunnerRegistration:
    factory: Callable[[], NucleusInferenceRunner]
    requires: tuple[str, ...]
    requires_accelerator: bool
    availability_checks: tuple[NucleusRunnerAvailabilityCheck, ...]
    execution_mode: NucleusRunnerExecutionMode
    child_process_timeout_seconds: float


_RUNNER_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_REGISTRY: dict[str, _NucleusRunnerRegistration] = {}
_ALIASES: dict[str, str] = {}
_BUILTIN_SCAN_DISABLED_FOR_TESTS = False


def register_nucleus_runner(
    runner_id: str,
    factory: Callable[[], NucleusInferenceRunner],
    requires: tuple[str, ...] = (),
    *,
    aliases: tuple[str, ...] = (),
    requires_accelerator: bool = False,
    availability_checks: tuple[NucleusRunnerAvailabilityCheck, ...] = (),
    execution_mode: NucleusRunnerExecutionMode = "in_process",
    child_process_timeout_seconds: float = DEFAULT_CHILD_PROCESS_TIMEOUT_SECONDS,
) -> None:
    """Register a canonical lowercase kebab-case nucleus runner factory, dependencies,
    aliases, and execution contract.

    Aliases resolve on lookup but are omitted from
    ``iter_available_nucleus_runners``. Raises ``ValueError`` or ``TypeError`` on
    invalid/duplicate IDs or aliases, non-callable factory/checks, unknown
    ``execution_mode``, or non-positive/non-finite timeout (s).
    """

    _validate_canonical_runner_id(runner_id)
    if not callable(factory):
        raise TypeError("factory must be callable")
    requires = _validate_requires(requires)
    availability_checks = _validate_availability_checks(availability_checks)
    execution_mode = _validate_execution_mode(execution_mode)
    timeout_seconds = _validate_child_process_timeout_seconds(
        child_process_timeout_seconds
    )
    if runner_id in _REGISTRY or runner_id in _ALIASES:
        raise ValueError(f"nucleus runner id {runner_id!r} is already registered")
    _REGISTRY[runner_id] = _NucleusRunnerRegistration(
        factory=factory,
        requires=requires,
        requires_accelerator=bool(requires_accelerator),
        availability_checks=availability_checks,
        execution_mode=execution_mode,
        child_process_timeout_seconds=timeout_seconds,
    )
    for alias in aliases:
        _register_nucleus_runner_alias(alias, runner_id)


def iter_available_nucleus_runners() -> tuple[NucleusRunnerInfo, ...]:
    """Return runnable canonical nucleus runners in registration order without importing
    torch.

    Checks accelerator presence only for ``in_process`` runners.
    """

    _scan_builtin_runners_once()
    available: list[NucleusRunnerInfo] = []
    for runner_id, registration in _REGISTRY.items():
        if _missing_requirements(
            registration,
            check_accelerator=registration.execution_mode == "in_process",
            import_accelerator=False,
        ):
            continue
        if _runtime_availability_reasons(registration):
            continue
        available.append(
            NucleusRunnerInfo(
                runner_id=runner_id,
                requires=registration.requires,
                requires_accelerator=registration.requires_accelerator,
                execution_mode=registration.execution_mode,
                child_process_timeout_seconds=(
                    registration.child_process_timeout_seconds
                ),
            )
        )
    return tuple(available)


def iter_nucleus_runner_options() -> tuple[NucleusRunnerOption, ...]:
    """Return all canonical nucleus runners with availability state in registration
    order without importing torch.
    """

    _scan_builtin_runners_once()
    options: list[NucleusRunnerOption] = []
    for runner_id, registration in _REGISTRY.items():
        missing = _missing_requirements(
            registration,
            check_accelerator=registration.execution_mode == "in_process",
            import_accelerator=False,
        )
        unavailable_reasons = (
            () if missing else _runtime_availability_reasons(registration)
        )
        options.append(
            NucleusRunnerOption(
                runner_id=runner_id,
                requires=registration.requires,
                missing_requirements=missing,
                unavailable_reasons=unavailable_reasons,
                execution_mode=registration.execution_mode,
                child_process_timeout_seconds=(
                    registration.child_process_timeout_seconds
                ),
            )
        )
    return tuple(options)


def nucleus_runner_requires_accelerator(runner_id: str) -> bool:
    """Return whether ``runner_id`` (canonical or alias) declares
    ``requires_accelerator``, or ``False`` if unregistered.
    """

    _scan_builtin_runners_once()
    registration = _REGISTRY.get(_ALIASES.get(runner_id, runner_id))
    return registration is not None and registration.requires_accelerator


def get_nucleus_runner_info(runner_id: str) -> NucleusRunnerInfo:
    """Return canonical ``NucleusRunnerInfo`` for ``runner_id`` or alias without
    importing torch.

    Raises ``NucleusRunnerUnknown`` if unregistered, or ``NucleusRunnerNotInstalled``
    if dependencies, in-process accelerator, or availability checks fail.
    """

    _scan_builtin_runners_once()
    canonical_id = _ALIASES.get(runner_id, runner_id)
    try:
        registration = _REGISTRY[canonical_id]
    except KeyError as exc:
        raise NucleusRunnerUnknown(
            runner_id,
            registered_runner_ids=tuple(_REGISTRY),
        ) from exc
    missing = _missing_requirements(
        registration,
        check_accelerator=registration.execution_mode == "in_process",
        import_accelerator=False,
    )
    if missing:
        raise NucleusRunnerNotInstalled(
            runner_id,
            missing_requirements=missing,
        )
    runtime_reasons = _runtime_availability_reasons(registration)
    if runtime_reasons:
        raise NucleusRunnerNotInstalled(
            runner_id,
            unavailable_reasons=runtime_reasons,
        )
    return NucleusRunnerInfo(
        runner_id=canonical_id,
        requires=registration.requires,
        requires_accelerator=registration.requires_accelerator,
        execution_mode=registration.execution_mode,
        child_process_timeout_seconds=registration.child_process_timeout_seconds,
    )


def get_nucleus_runner(runner_id: str) -> NucleusInferenceRunner:
    """Instantiate the nucleus runner for ``runner_id`` or alias.

    Raises ``NucleusRunnerUnknown`` if unregistered, or ``NucleusRunnerNotInstalled``
    if dependencies, accelerator presence (refusing child-process accelerator runners
    when torch is not yet imported), or availability checks fail.
    """

    _scan_builtin_runners_once()
    canonical_id = _ALIASES.get(runner_id, runner_id)
    try:
        registration = _REGISTRY[canonical_id]
    except KeyError as exc:
        raise NucleusRunnerUnknown(
            runner_id,
            registered_runner_ids=tuple(_REGISTRY),
        ) from exc
    missing = _missing_requirements(
        registration,
        check_accelerator=True,
        import_accelerator=registration.execution_mode == "in_process",
    )
    if missing:
        raise NucleusRunnerNotInstalled(
            runner_id,
            missing_requirements=missing,
        )
    runtime_reasons = _runtime_availability_reasons(registration)
    if runtime_reasons:
        raise NucleusRunnerNotInstalled(
            runner_id,
            unavailable_reasons=runtime_reasons,
        )
    return registration.factory()


def _register_nucleus_runner_alias(alias_id: str, canonical_runner_id: str) -> None:
    if not isinstance(alias_id, str) or not alias_id.strip():
        raise ValueError("alias_id must be a non-empty string")
    if alias_id in _REGISTRY or alias_id in _ALIASES:
        raise ValueError(f"nucleus runner alias {alias_id!r} is already registered")
    if canonical_runner_id not in _REGISTRY:
        raise ValueError(
            f"cannot alias {alias_id!r} to unknown runner {canonical_runner_id!r}"
        )
    _ALIASES[alias_id] = canonical_runner_id


def _scan_builtin_runners_once() -> None:
    if _BUILTIN_SCAN_DISABLED_FOR_TESTS:
        return
    if BUILTIN_NUCLEUS_RUNNER_IDS.issubset(_REGISTRY):
        return
    for module_name in BUILTIN_NUCLEUS_RUNNER_MODULES:
        if module_name not in sys.modules:
            import_module(module_name)


def _missing_requirements(
    registration: _NucleusRunnerRegistration,
    *,
    check_accelerator: bool,
    import_accelerator: bool = True,
) -> tuple[str, ...]:
    missing: list[str] = []
    for module_name in registration.requires:
        try:
            available = find_spec(module_name) is not None
        except (ModuleNotFoundError, ValueError):
            available = False
        if not available:
            missing.append(module_name)
    if check_accelerator and registration.requires_accelerator:
        if not import_accelerator and "torch" not in sys.modules:
            missing.append("cuda_or_mps")
            return tuple(missing)
        device = probe_device()
        if not (device.cuda_available or device.mps_available):
            missing.append("cuda_or_mps")
    return tuple(missing)


def _runtime_availability_reasons(
    registration: _NucleusRunnerRegistration,
) -> tuple[str, ...]:
    """Evaluate host availability checks in order and return non-empty blocker strings."""

    reasons: list[str] = []
    for check in registration.availability_checks:
        reason = check()
        if reason is not None and str(reason).strip():
            reasons.append(str(reason).strip())
    return tuple(reasons)


def _validate_canonical_runner_id(runner_id: str) -> None:
    if not isinstance(runner_id, str) or not runner_id:
        raise ValueError("runner_id must be a non-empty string")
    if _RUNNER_ID_PATTERN.fullmatch(runner_id) is None:
        raise ValueError(
            "runner_id must be lowercase kebab-case with letters, digits, "
            f"and hyphens only; got {runner_id!r}"
        )


def _validate_requires(requires: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(requires, tuple):
        raise TypeError("requires must be a tuple of importable module names")
    for module_name in requires:
        if not isinstance(module_name, str) or not module_name.strip():
            raise ValueError("requires entries must be non-empty strings")
    return tuple(requires)


def _validate_availability_checks(
    availability_checks: tuple[NucleusRunnerAvailabilityCheck, ...],
) -> tuple[NucleusRunnerAvailabilityCheck, ...]:
    if not isinstance(availability_checks, tuple):
        raise TypeError("availability_checks must be a tuple of callables")
    for check in availability_checks:
        if not callable(check):
            raise TypeError("availability_checks entries must be callable")
    return tuple(availability_checks)


def _validate_execution_mode(
    execution_mode: NucleusRunnerExecutionMode,
) -> NucleusRunnerExecutionMode:
    if execution_mode not in {"in_process", "child_process"}:
        raise ValueError(
            "execution_mode must be 'in_process' or 'child_process'; "
            f"got {execution_mode!r}"
        )
    return execution_mode


def _validate_child_process_timeout_seconds(value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(
            "child_process_timeout_seconds must be a positive finite number"
        )
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "child_process_timeout_seconds must be a positive finite number"
        ) from exc
    import math as _math

    if not _math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(
            "child_process_timeout_seconds must be a positive finite number"
        )
    return timeout


def _clear_nucleus_runner_registry_for_tests() -> None:
    """Reset registry state for tests that need isolated registrations."""

    global _BUILTIN_SCAN_DISABLED_FOR_TESTS
    _REGISTRY.clear()
    _ALIASES.clear()
    _BUILTIN_SCAN_DISABLED_FOR_TESTS = True


__all__ = [
    "NucleusInferenceRunner",
    "NucleusRunnerAvailabilityCheck",
    "NucleusRunnerExecutionMode",
    "NucleusRunnerInfo",
    "NucleusRunnerOption",
    "get_nucleus_runner_info",
    "get_nucleus_runner",
    "iter_available_nucleus_runners",
    "iter_nucleus_runner_options",
    "nucleus_runner_requires_accelerator",
    "register_nucleus_runner",
]
