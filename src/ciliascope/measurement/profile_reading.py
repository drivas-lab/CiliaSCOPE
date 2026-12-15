"""Read and validate a measurement profile YAML, reporting faults in plain file-level
terms.

Checks structure and estimator registration before delegating to
``MeasurementProfile.from_dict``, keeping the underlying contract/parser exception as
``__cause__``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import yaml

from ciliascope.contracts.measurement_profile import ALL_QUANTITIES, MeasurementProfile
from ciliascope.contracts.measurement_roles import UnreadProfileSetting
from ciliascope.io.yaml_files import read_yaml
from ciliascope.measurement.registry import UnregisteredEstimator, describe_estimator

_ESTIMATOR_KEYS = ("estimator_id", "quantity", "version")
_ROLE_BINDING_KEYS = ("role_kind", "marker_id", "geometry", "version")

# Python's names for the kinds of value a YAML file can hold, in words.
_KIND_WORDS = {
    "str": "text",
    "int": "a whole number",
    "float": "a number",
    "bool": "true or false",
    "dict": "a mapping",
    "list": "a list",
    "tuple": "a list",
    "NoneType": "nothing",
}
_KIND_PATTERN = re.compile(r"\b(?:a |an )?(" + "|".join(_KIND_WORDS) + r")\b")
# ``estimators['length'].parameters`` as the file's reader would say it.
_ESTIMATOR_SUBSCRIPT = re.compile(r"estimators\[\s*'([^']+)'\s*\](?:\.(\w+))?")
# A Python list or tuple of quoted names, ``['a', 'b']``, as ``a, b``.
_QUOTED_NAMES = re.compile(r"[\[(]((?:'[^']*'(?:,\s*)?)+)[\])]")


class MeasurementProfileUnusable(ValueError):
    """``ValueError`` for an unusable measurement profile, carrying ``label``,
    ``problem``, and full ``sentence``.
    """

    def __init__(self, label: str, problem: str) -> None:
        self.label = label
        self.problem = problem
        self.sentence = f"the measurement profile {label} cannot be used: {problem}."
        super().__init__(self.sentence)


def profile_label(profile_path: str | Path) -> str:
    """How the person named the profile: its preset name, else its path."""

    from ciliascope.knowledge import KnowledgePackError
    from ciliascope.knowledge.registry import (
        read_measurement_profile_presets,
        report_unreadable_measurement_profile_presets,
    )

    path = Path(profile_path)
    try:
        reading = read_measurement_profile_presets()
    except (KnowledgePackError, OSError):
        # The packaged presets or the lab pack directory cannot be read.
        # The label is only a name for a profile already in hand, so it
        # falls back to the path; reading the profile itself reports the
        # fault.
        return str(path)
    # A user or lab preset file left out is named once on stderr; this
    # caller has nowhere else to say it.
    report_unreadable_measurement_profile_presets(reading.unreadable)
    for preset in reading.presets:
        if Path(preset.source_path).resolve() == path.resolve():
            return preset.name
    return str(path)


def _kind_words(text: str) -> str:
    return _KIND_PATTERN.sub(lambda match: _KIND_WORDS[match.group(1)], text)


def plain_problem(error: BaseException) -> str:
    """The contract's refusal as one clause: no type names, no full stop of its own."""

    if isinstance(error, UnreadProfileSetting):
        return f"it {error.clause}"
    text = str(error).strip()
    if isinstance(error, KeyError):
        # A setting the contract looked up and did not find.
        text = f"it does not give {text.strip(chr(39))}"
    text = _ESTIMATOR_SUBSCRIPT.sub(
        lambda match: (
            f"the {match.group(2)} of the estimator for {match.group(1)}"
            if match.group(2)
            else f"the estimator for {match.group(1)}"
        ),
        text,
    )
    text = _QUOTED_NAMES.sub(lambda match: match.group(1).replace("'", ""), text)
    text = _kind_words(text).rstrip(".")
    # One sentence: the contract's few multi-sentence refusals read as one.
    return re.sub(r"\.\s+(?=\S)", "; ", text)


def _shape_problem(payload: object) -> str | None:
    """What a file's shape lacks to be a measurement profile, or ``None``."""

    if not isinstance(payload, Mapping):
        return "it does not hold a profile's settings"
    estimators = payload.get("estimators")
    if not isinstance(estimators, Mapping) or not estimators:
        return "it lists no estimators"
    profile_id = payload.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        return "it does not give the profile a name (profile_id)"
    missing = [quantity for quantity in ALL_QUANTITIES if quantity not in estimators]
    if missing:
        return f"it has no estimator for {', '.join(missing)}"
    unknown = sorted(str(quantity) for quantity in estimators if quantity not in ALL_QUANTITIES)
    if unknown:
        return f"it names quantities that are not measured: {', '.join(unknown)}"
    for quantity, estimator in estimators.items():
        if not isinstance(estimator, Mapping):
            return f"the estimator for {quantity} is not a mapping of its settings"
        absent = [key for key in _ESTIMATOR_KEYS if key not in estimator]
        if absent:
            return f"the estimator for {quantity} does not give its {', '.join(absent)}"
        if estimator.get("quantity") != quantity:
            return (
                f"the estimator listed under {quantity} says it measures "
                f"{estimator.get('quantity')}"
            )
        unregistered = _unregistered_estimator_problem(
            str(quantity), str(estimator.get("estimator_id"))
        )
        if unregistered is not None:
            return unregistered
    if "ciliation_eligibility" not in payload:
        return (
            "it does not state which parent links count toward the ciliation rate "
            "(ciliation_eligibility)"
        )
    bindings = payload.get("role_bindings", ())
    if not isinstance(bindings, (list, tuple)):
        return "its role_bindings are not a list"
    for index, binding in enumerate(bindings, start=1):
        if not isinstance(binding, Mapping):
            return f"role binding {index} is not a mapping of its settings"
        absent = [key for key in _ROLE_BINDING_KEYS if key not in binding]
        if absent:
            return f"role binding {index} does not give its {', '.join(absent)}"
    return None


def _unregistered_estimator_problem(quantity: str, estimator_id: str) -> str | None:
    """Why an estimator this build does not provide cannot be used, or ``None``."""

    # Imported here: the built-in estimators pull in the numerics, which a
    # caller reading a profile only to show it does not otherwise need.
    from ciliascope.measurement.estimators.builtins import (
        ensure_builtin_estimators_registered,
    )

    ensure_builtin_estimators_registered()
    try:
        describe_estimator(quantity, estimator_id)
    except UnregisteredEstimator as refusal:
        return str(refusal)
    return None


def _read_problem(path: Path, error: BaseException) -> str:
    """Why the file could not be read as YAML, as a clause for the refusal sentence."""
    if isinstance(error, FileNotFoundError):
        return "there is no file there"
    if isinstance(error, IsADirectoryError) or (isinstance(error, OSError) and path.is_dir()):
        return "it is a folder, not a file"
    if isinstance(error, PermissionError):
        return "the file could not be opened (permission denied)"
    if isinstance(error, OSError):
        return "the file could not be read"
    if isinstance(error, UnicodeDecodeError):
        return "it is not a text file"
    if isinstance(error, yaml.YAMLError):
        mark = getattr(error, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        return f"it is not valid YAML{where}"
    return "it does not hold a profile's settings"


def read_measurement_profile(
    profile_path: str | Path, *, label: str | None = None
) -> MeasurementProfile:
    """Load and validate the measurement profile YAML at ``profile_path``.

    Raises ``MeasurementProfileUnusable`` (with underlying parser/contract error as
    ``__cause__``) if unreadable, structurally incomplete, referencing an
    unregistered estimator, or rejected by ``MeasurementProfile.from_dict``.
    """

    path = Path(profile_path)
    try:
        payload = read_yaml(path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as error:
        raise MeasurementProfileUnusable(
            label or profile_label(path), _read_problem(path, error)
        ) from error
    problem = _shape_problem(payload)
    if problem is not None:
        unusable = MeasurementProfileUnusable(label or profile_label(path), problem)
        # The contract's own refusal of the same file, kept as the cause so
        # the log and the run record hold it as well.
        try:
            MeasurementProfile.from_dict(payload)
        except Exception as contract_error:  # noqa: BLE001 - kept as the cause only
            raise unusable from contract_error
        raise unusable
    try:
        return MeasurementProfile.from_dict(payload)
    except (KeyError, TypeError, ValueError) as error:
        raise MeasurementProfileUnusable(
            label or profile_label(path), plain_problem(error)
        ) from error


__all__ = [
    "MeasurementProfileUnusable",
    "plain_problem",
    "profile_label",
    "read_measurement_profile",
]
