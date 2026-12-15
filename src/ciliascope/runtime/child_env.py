"""Environment variables and helpers for supervised inference child processes.

Names the device, runner-registration, log-directory and profile-pinning
variables the parent sets for an inference child. Variables owned by another
layer stay with that layer: CPU containment in :mod:`ciliascope.runtime.cpu_containment`,
supervision proof and heartbeat in :mod:`ciliascope.runtime.runtime_safety`,
the Cellpose stage-status file in its diagnostics module, and the user model
root in the model profile store. The module
imports nothing heavy, so a child can read these names before it applies CPU
containment.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

from ciliascope.runtime.provenance import loaded_source_root
from ciliascope.runtime.runtime_safety import SUPERVISED_CHILD_ENV_VAR

# The device the parent chose ("cpu", "cuda:N" or "mps"). The child uses it
# as given rather than probing again, so the device in the run record is the
# one the parent decided on.
INFERENCE_DEVICE_ENV_VAR = "CILIASCOPE_INFERENCE_DEVICE"
# Comma-separated modules the child imports so their runners register.
INFERENCE_REGISTRATION_MODULES_ENV_VAR = "CILIASCOPE_INFERENCE_REGISTRATION_MODULES"
# Where supervised runs write their run directories (default
# ``~/.ciliascope/inference_runs``). A child points it at its own run
# directory, so a worker it supervises in turn (the nnU-Net predict, for one)
# logs inside the run the user can see and the bug report collects.
INFERENCE_LOG_DIR_ENV_VAR = "CILIASCOPE_INFERENCE_LOG_DIR"

# Model selection. The parent pins the profiles the user selected so the
# child's runner factory loads those weights and records their ids.
CILIUM_PROFILE_ID_ENV_VAR = "CILIASCOPE_CILIUM_PROFILE_ID"
NUCLEUS_PROFILE_ID_ENV_VAR = "CILIASCOPE_NUCLEUS_PROFILE_ID"
NUCLEUS_CHECKPOINT_PATH_ENV_VAR = "CILIASCOPE_NUCLEUS_CHECKPOINT_PATH"
NUCLEUS_DIAMETER_PX_ENV_VAR = "CILIASCOPE_NUCLEUS_DIAMETER_PX"
MODEL_SELECTION_ENV_VARS = (
    CILIUM_PROFILE_ID_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
    NUCLEUS_DIAMETER_PX_ENV_VAR,
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
)


def nucleus_diameter_px_from_env() -> float | None:
    """The nucleus diameter in pixels this child was started with, or ``None``.

    A warm worker keeps the environment it started with, so this is the
    diameter of the request that started it; a runner served across
    requests with different diameters takes the diameter as a per-request
    argument instead. ``None`` (Cellpose-SAM then
    estimates the diameter from the image) when the variable is absent or
    not a positive finite number.
    """

    import math

    raw = os.environ.get(NUCLEUS_DIAMETER_PX_ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or not (value > 0.0):
        return None
    return value


def strip_model_selection_env(env: MutableMapping[str, str]) -> None:
    """Drop inherited model-selection variables from a child environment.

    A value exported in the user's shell would otherwise select a model the
    caller did not pin; the caller's own selection is layered on afterwards.
    """

    for name in MODEL_SELECTION_ENV_VARS:
        env.pop(name, None)


def child_source_roots() -> tuple[str, ...]:
    """Return the import roots a child needs to run the same CiliaSCOPE as this process.

    The one root is the directory the running ``ciliascope`` package was
    imported from. Every child environment that sets ``PYTHONPATH`` puts it
    first, so a child given an explicit ``PYTHONPATH`` imports this source
    tree rather than another copy installed in the environment.
    """

    return (str(loaded_source_root()),)


def with_child_source_roots(env: dict[str, str]) -> dict[str, str]:
    """Put :func:`child_source_roots` ahead of any ``PYTHONPATH`` already in ``env``.

    Entries already present are kept after the roots, once each.
    """

    leading = list(child_source_roots())
    existing = env.get("PYTHONPATH", "")
    entries = [
        entry
        for entry in existing.split(os.pathsep)
        if entry and entry not in leading
    ]
    env["PYTHONPATH"] = os.pathsep.join([*leading, *entries])
    return env


def child_env_with_current_source_root(env: dict[str, str]) -> dict[str, str]:
    """Prefer this source tree when supervised children import CiliaSCOPE.

    Applies :func:`with_child_source_roots` and marks the environment as that
    of a supervised child.
    """

    with_child_source_roots(env)
    env[SUPERVISED_CHILD_ENV_VAR] = "1"
    return env
