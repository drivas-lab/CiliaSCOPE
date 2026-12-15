"""The record of the settings a CiliaSCOPE trainer trains with.

Most trainer settings are read from environment variables, and many fall back
to a trainer default when their variable is unset: continuous spatial
augmentation, skeleton recall and its weight, the base-head loss weight, the
distillation weight and temperature, the pericentrin withholding rate. The
runner records the variables a run was given, which says nothing about the
values the trainer took from its own defaults. So at the start of training
every CiliaSCOPE trainer writes ``trainer_settings.yaml`` into its fold's output
folder::

    trainer_name: nnUNetTrainerAuxHeads
    settings:
      base_loss_weight: {value: 0.1, source: default, variable: CILIASCOPE_BASE_LOSS_WEIGHT}
      ...

Each setting has its value as the training code holds it, the variable it is
read from (``null`` when it has none), and its source: ``environment`` when the
value was read from that variable, ``default`` when the variable was unset or
blank and the trainer took its default, and ``fixed`` when the trainer class
sets the value itself (with no variable, or overriding the variable).

A continued run must train on the settings it started with. It refuses before
training when the record of the run it continues is missing or unreadable, or
when any setting's value differs, and exits with
:data:`EXIT_TRAINER_SETTINGS_CHANGED`, the training runner's exit code for a
continuation it refuses. Where a value came from may differ: a variable set to
the value the trainer defaults to trains the same run.

This module imports no torch or nnU-Net, so the training runner reads the
record with it too.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml_document, write_yaml

#: The record's file name, in the fold's output folder.
TRAINER_SETTINGS_RECORD_NAME = "trainer_settings.yaml"

#: Exit code of a training process that refuses to continue a run: the training
#: runner's ``EXIT_CONTINUATION_REFUSED``, so the runner reports a settings
#: change as it reports any other refused continuation.
EXIT_TRAINER_SETTINGS_CHANGED = 44

SOURCE_ENVIRONMENT = "environment"
SOURCE_DEFAULT = "default"
SOURCE_FIXED = "fixed"
SETTING_SOURCES = (SOURCE_ENVIRONMENT, SOURCE_DEFAULT, SOURCE_FIXED)

_ENTRY_FIELDS = frozenset({"value", "source", "variable"})
_RECORD_FIELDS = frozenset({"trainer_name", "settings"})


@dataclass(frozen=True)
class ResolvedSetting:
    """One setting as the trainer holds it.

    Attributes
    ----------
    value : bool, int, float or str
        The value the training code uses. Never ``None``: a setting the trainer
        could not resolve stops the run rather than being recorded empty.
    source : str
        ``"environment"``, ``"default"`` or ``"fixed"`` (see the module docstring).
    variable : str or None
        The environment variable the setting is read from; required unless the
        source is ``"fixed"``.

    Raises
    ------
    ValueError
        If the value is ``None``, not a bool, int, float or str, or a non-finite
        float; if the source is unknown; or if a non-fixed setting names no
        variable.
    """

    value: bool | int | float | str
    source: str
    variable: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, float):
            if not math.isfinite(self.value):
                raise ValueError(f"a trainer setting must be finite, got {self.value!r}")
        elif not isinstance(self.value, (bool, int, str)):
            raise ValueError(
                f"a trainer setting must be a bool, int, float or str, got {self.value!r}"
            )
        if self.source not in SETTING_SOURCES:
            raise ValueError(f"setting source must be one of {SETTING_SOURCES}, got {self.source!r}")
        if self.source != SOURCE_FIXED and not self.variable:
            raise ValueError(f"a setting with source {self.source!r} must name its variable")

    def to_mapping(self) -> dict[str, object]:
        return {"value": self.value, "source": self.source, "variable": self.variable}


def variable_setting(value, variable: str) -> ResolvedSetting:
    """A setting read from ``variable``: from the environment when it is set and not blank.

    The CiliaSCOPE readers all treat an unset and a blank variable alike and
    return the trainer default for both, so this is the source of a value such a
    reader returned.
    """
    raw = os.environ.get(variable)
    source = SOURCE_DEFAULT if raw is None or not raw.strip() else SOURCE_ENVIRONMENT
    return ResolvedSetting(_native(value), source, variable)


def fixed_setting(value, variable: str | None = None) -> ResolvedSetting:
    """A setting the trainer class sets itself, over ``variable`` when it names one."""
    return ResolvedSetting(_native(value), SOURCE_FIXED, variable)


def _native(value):
    # NumPy scalars and other number-likes are recorded as plain Python values.
    if isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


class TrainerSettingsChanged(SystemExit):
    """A continued run's settings differ from the run it continues, or its record is missing.

    Exits the training process with :data:`EXIT_TRAINER_SETTINGS_CHANGED`;
    ``str()`` of the exception is the reason.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(EXIT_TRAINER_SETTINGS_CHANGED)
        self.reason = reason

    def __str__(self) -> str:
        return self.reason


def trainer_settings_record(trainer_name: str, settings: Mapping[str, ResolvedSetting]) -> dict:
    """The record written for ``settings``, sorted by setting name."""
    return {
        "trainer_name": str(trainer_name),
        "settings": {name: settings[name].to_mapping() for name in sorted(settings)},
    }


def read_trainer_settings_record(path: str | Path) -> dict:
    """Read and check a trainer settings record.

    Returns
    -------
    dict
        ``{"trainer_name": str, "settings": {name: {"value", "source", "variable"}}}``.

    Raises
    ------
    FileNotFoundError
        If there is no record at ``path``.
    ValueError
        If the record is not that shape, or an entry is not a valid
        :class:`ResolvedSetting`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no trainer settings record at {path}")
    document = read_yaml_document(path)
    if not isinstance(document, Mapping) or set(document) != _RECORD_FIELDS:
        raise ValueError(f"{path} must hold exactly {sorted(_RECORD_FIELDS)}")
    settings = document["settings"]
    if not isinstance(document["trainer_name"], str) or not isinstance(settings, Mapping) or not settings:
        raise ValueError(f"{path} must name its trainer and hold at least one setting")
    for name, entry in settings.items():
        if not isinstance(entry, Mapping) or set(entry) != _ENTRY_FIELDS:
            raise ValueError(f"{path}: setting {name!r} must hold exactly {sorted(_ENTRY_FIELDS)}")
        try:
            ResolvedSetting(entry["value"], entry["source"], entry["variable"])
        except ValueError as error:
            raise ValueError(f"{path}: setting {name!r}: {error}") from error
    return {"trainer_name": document["trainer_name"], "settings": dict(settings)}


def record_or_check_trainer_settings(
    output_folder: str | Path,
    trainer_name: str,
    settings: Mapping[str, ResolvedSetting],
    *,
    continuing: bool,
) -> Path:
    """Write the record for a fresh run; for a continued run, require the stopped run's.

    Parameters
    ----------
    output_folder : str or Path
        The fold's output folder; created if missing.
    trainer_name : str
        The trainer class's name.
    settings : Mapping[str, ResolvedSetting]
        Every setting the trainer resolved.
    continuing : bool
        Whether the run continues from a checkpoint.

    Returns
    -------
    Path
        The record's path. A continued run leaves the existing record untouched.

    Raises
    ------
    TrainerSettingsChanged
        On a continued run whose record is missing or unreadable, was written by
        another trainer, or differs in any setting's value; the reason names
        each setting that was added, removed or changed. A setting whose value
        is the same and whose source differs is not a change.
    """
    path = Path(output_folder) / TRAINER_SETTINGS_RECORD_NAME
    record = trainer_settings_record(trainer_name, settings)
    if not continuing:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(path, record)
        return path
    try:
        stopped = read_trainer_settings_record(path)
    except (OSError, ValueError) as error:
        raise TrainerSettingsChanged(
            f"cannot continue training: the record of the settings the stopped run "
            f"trained with cannot be read ({error})"
        ) from error
    if stopped["trainer_name"] != record["trainer_name"]:
        raise TrainerSettingsChanged(
            f"cannot continue training: {path} was written by {stopped['trainer_name']}, "
            f"not {record['trainer_name']}"
        )
    before, now = stopped["settings"], record["settings"]
    differences = [
        f"{name}: {_describe(before.get(name))} -> {_describe(now.get(name))}"
        for name in sorted(set(before) | set(now))
        if _typed_value(before.get(name)) != _typed_value(now.get(name))
    ]
    if differences:
        raise TrainerSettingsChanged(
            "cannot continue training: the trainer settings differ from those the "
            f"stopped run trained with ({path}): " + "; ".join(differences)
        )
    return path


def _typed_value(entry):
    # The value with its type, so that True and 1, or 1 and 1.0, are different
    # settings; None for a setting one of the two records lacks.
    if entry is None:
        return None
    return (type(entry["value"]).__name__, entry["value"])


def _describe(entry) -> str:
    if entry is None:
        return "absent"
    return f"{entry['value']!r} ({entry['source']})"
