"""Three-layer overlay loader for the CiliaSCOPE knowledge pack.

Layer order is built-in, user, then lab pack. Later layers replace earlier
entries by catalog key; a one-key ``disabled: true`` marker removes an entry.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

import yaml

from ciliascope.knowledge.types import (
    ChannelConvention,
    CohortPatternSpec,
    MeasurementProfilePreset,
    PixelSizeCatalogEntry,
    SampleIdPatternSpec,
)
from ciliascope.knowledge.yaml_io import (
    KnowledgeSchemaError,
    load_channel_convention_yaml,
    load_cohort_patterns_yaml,
    load_measurement_profile_preset_yaml,
    load_pixel_size_catalog_yaml,
    load_sample_id_patterns_yaml,
)
from ciliascope.io.yaml_files import read_yaml_document


class KnowledgePackError(Exception):
    """Raised when a knowledge-pack file or directory is malformed."""


_DEFAULT: Final = object()

# Filename suffix of the curvature-verification payload that sits beside a
# measurement profile. Restated here rather than imported: the measurement
# module that owns it also pulls in the estimator registry and the
# numba-compiled numerical kernels, which loading the knowledge pack does not
# need. A test asserts the two spellings stay equal.
PROFILE_SIDECAR_SUFFIX: Final = ".curvature_verification.yaml"

_BUILTIN_CHANNEL_CONVENTION_ORDER: Final = {
    "leica_mica_double_dash": 0,
    "leica_lasx_per_image": 1,
    "keyence_bzx_cilia_annotation_ch_one_based": 2,
    "keyence_bzx_analyzer_cube_suffix": 3,
    "generic_numeric": 4,
}


def _builtin_root() -> Path:
    """Return the path to the package's built-in knowledge data directory."""
    return Path(__file__).parent / "data"


def _user_root() -> Path | None:
    candidate = Path.home() / ".ciliascope" / "knowledge"
    return candidate if candidate.is_dir() else None


def _lab_root() -> Path | None:
    raw = os.environ.get("CILIASCOPE_KNOWLEDGE_PACK")
    if raw:
        candidate = Path(raw)
        if not candidate.is_dir():
            raise KnowledgePackError(
                f"CILIASCOPE_KNOWLEDGE_PACK points at {candidate}, which is not a directory"
            )
        return candidate
    candidate = _installed_bundle_knowledge_root()
    if candidate is None:
        return None
    return candidate


def _installed_bundle_knowledge_root() -> Path | None:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if not (candidate / "pixi.toml").is_file():
            continue
        knowledge = candidate / "knowledge"
        if knowledge.is_dir():
            return knowledge
    return None


def _layer_dir(root: Path | None, subdir: str) -> Path | None:
    if root is None:
        return None
    candidate = root / subdir
    return candidate if candidate.is_dir() else None


def _is_disabled_marker(path: Path) -> bool:
    """Return True if ``path`` is a one-key ``disabled: true`` marker.

    A file this cannot read is not a marker and is not decided here: it
    falls through to the schema loader, which reports it against its own
    path. Deciding it here would mean two error paths for one unreadable
    file, and this one runs first for every layer file.
    """

    try:
        raw = read_yaml_document(path)
    except (yaml.YAMLError, UnicodeDecodeError, OSError):
        return False
    return isinstance(raw, dict) and set(raw) == {"disabled"} and raw["disabled"] is True


def _path_aliases(path: Path) -> tuple[str, ...]:
    stem = path.stem
    normalized = stem.replace("-", "_")
    return (stem,) if normalized == stem else (stem, normalized)


def _resolve_layer_dir(
    value: Path | None | object,
    *,
    root: Path | None,
    subdir: str,
) -> Path | None:
    if value is _DEFAULT:
        return _layer_dir(root, subdir)
    if value is None:
        return None
    return Path(value)


def load_channel_conventions(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> tuple[ChannelConvention, ...]:
    """Load channel conventions from built-in, user, and lab layers."""
    builtin = _resolve_layer_dir(
        builtin_dir, root=_builtin_root(), subdir="channel_conventions"
    )
    user = _resolve_layer_dir(user_dir, root=_user_root(), subdir="channel_conventions")
    lab = _resolve_layer_dir(lab_dir, root=_lab_root(), subdir="channel_conventions")

    by_name: dict[str, ChannelConvention] = {}
    name_by_path_alias: dict[str, str] = {}
    disabled: set[str] = set()

    for layer in (d for d in (builtin, user, lab) if d is not None):
        for yaml_path in sorted(layer.glob("*.yaml")):
            if _is_disabled_marker(yaml_path):
                for alias in _path_aliases(yaml_path):
                    target_name = name_by_path_alias.get(alias, alias)
                    disabled.add(target_name)
                    by_name.pop(target_name, None)
                continue
            try:
                conv = load_channel_convention_yaml(yaml_path)
            except KnowledgeSchemaError as err:
                # The schema error already names the file it came from.
                raise KnowledgePackError(str(err)) from err
            by_name[conv.name] = conv
            for alias in (*_path_aliases(yaml_path), conv.name):
                name_by_path_alias[alias] = conv.name
            disabled.discard(conv.name)

    names = sorted(
        (name for name in by_name if name not in disabled),
        key=lambda name: (_BUILTIN_CHANNEL_CONVENTION_ORDER.get(name, 100), name),
    )
    return tuple(by_name[name] for name in names)


@dataclass(frozen=True)
class UnreadablePresetFile:
    """A user- or lab-layer preset file that could not be read, and why.

    ``reason`` is the reader's own error text without the leading path,
    which ``path`` carries. ``names`` are the names a person could use for
    the preset the file was meant to hold: the file name's stem (and its
    underscore spelling) and, when the YAML itself still parses, the name
    its ``preset`` block declares.
    """

    path: Path
    layer: str
    reason: str
    names: tuple[str, ...]

    def sentence(self) -> str:
        """One line naming the file and the reason, for a log or a terminal."""

        return (
            f"the {self.layer} measurement-profile preset {self.path} cannot be "
            f"read by this version of CiliaSCOPE and is not offered: {self.reason}"
        )


@dataclass(frozen=True)
class MeasurementProfilePresetReading:
    """The presets that were read, and the overlay files that could not be."""

    presets: tuple[MeasurementProfilePreset, ...]
    unreadable: tuple[UnreadablePresetFile, ...]

    def unreadable_named(self, name: str) -> UnreadablePresetFile | None:
        """The unreadable file a person most likely meant by ``name``, if any.

        A later layer wins, as it would have had the file been readable.
        """

        for problem in reversed(self.unreadable):
            if name in problem.names:
                return problem
        return None


_LAYER_NAMES: Final = ("built-in", "user", "lab")


def _strip_path_prefix(message: str, path: Path) -> str:
    prefix = f"{path}: "
    return message[len(prefix):] if message.startswith(prefix) else message


def _declared_preset_name(path: Path) -> str | None:
    """The ``preset.name`` a file declares, when its YAML parses at all."""

    try:
        raw = read_yaml_document(path)
    except (yaml.YAMLError, UnicodeDecodeError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    block = raw.get("preset")
    if not isinstance(block, dict):
        return None
    name = block.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else None


def load_measurement_profile_presets(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> tuple[MeasurementProfilePreset, ...]:
    """Load named measurement-profile presets from all three layers, strictly.

    Every file in every layer must read; the first that does not raises
    :class:`KnowledgePackError` naming it. A caller that should keep
    working past an unreadable user or lab file, and can say which file
    was left out, reads with :func:`read_measurement_profile_presets`.
    """

    reading = read_measurement_profile_presets(
        builtin_dir=builtin_dir, user_dir=user_dir, lab_dir=lab_dir
    )
    if reading.unreadable:
        first = reading.unreadable[0]
        raise KnowledgePackError(f"{first.path}: {first.reason}")
    return reading.presets


def read_measurement_profile_presets(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> MeasurementProfilePresetReading:
    """Read named measurement-profile presets from all three layers.

    Overlay semantics match the channel conventions: a later layer
    replaces an earlier preset of the same name, and a one-key
    ``disabled: true`` file removes one. A lab that wants its own
    committed estimator picks drops a preset file into
    ``~/.ciliascope/knowledge/measurement_profiles/`` and it is selectable
    everywhere a built-in preset is, without editing a packaged file.

    The user and lab layers are read file by file. A file there that does
    not read (broken YAML, or a profile saved by an earlier version that
    this version's profile contract refuses) is left out and returned in
    ``unreadable`` with its reason, so one such file cannot hide every
    other preset. A packaged file that does not read raises
    :class:`KnowledgePackError`: it is a defect in the installed tool, not
    a file the person can fix.

    Ordering is by name so the sequence a picker renders does not depend
    on filesystem iteration order. Presets whose estimator picks and
    parameters are all calibrated sort ahead of exploratory ones, so a
    consumer that renders the list in order does not lead with the entry
    that must not be reported.
    """

    builtin = _resolve_layer_dir(
        builtin_dir, root=_builtin_root(), subdir="measurement_profiles"
    )
    user = _resolve_layer_dir(user_dir, root=_user_root(), subdir="measurement_profiles")
    lab = _resolve_layer_dir(lab_dir, root=_lab_root(), subdir="measurement_profiles")

    by_name: dict[str, MeasurementProfilePreset] = {}
    name_by_path_alias: dict[str, str] = {}
    disabled: set[str] = set()
    unreadable: list[UnreadablePresetFile] = []

    for layer_name, layer in zip(_LAYER_NAMES, (builtin, user, lab)):
        if layer is None:
            continue
        for yaml_path in sorted(layer.glob("*.yaml")):
            # The curvature-verification payload sits beside its profile
            # under a compound suffix. It is an adjacent artifact, not a
            # preset, and parsing it as one would fail on every field.
            if yaml_path.name.endswith(PROFILE_SIDECAR_SUFFIX):
                continue
            if _is_disabled_marker(yaml_path):
                # A marker names the file it switches off, but a preset file
                # need not be named after the preset inside it, so resolve the
                # filename to the declared name first. Keying removal on the
                # filename alone would leave a preset filed under a different
                # name unreachable.
                for alias in _path_aliases(yaml_path):
                    target_name = name_by_path_alias.get(alias, alias)
                    disabled.add(target_name)
                    by_name.pop(target_name, None)
                continue
            try:
                preset = load_measurement_profile_preset_yaml(yaml_path)
            except KnowledgeSchemaError as err:
                if layer_name == "built-in":
                    # The schema error already names the file it came from.
                    raise KnowledgePackError(str(err)) from err
                declared = _declared_preset_name(yaml_path)
                aliases = _path_aliases(yaml_path)
                names = aliases if declared is None or declared in aliases else (*aliases, declared)
                unreadable.append(
                    UnreadablePresetFile(
                        path=yaml_path,
                        layer=layer_name,
                        reason=_strip_path_prefix(str(err), yaml_path),
                        names=names,
                    )
                )
                # The file was meant to replace any earlier preset it shares a
                # name with. Leaving that earlier preset on offer would measure
                # with estimators the person set out to override, under the
                # name they gave their own, so it is withdrawn too.
                for name in names:
                    by_name.pop(name_by_path_alias.get(name, name), None)
                continue
            by_name[preset.name] = preset
            for alias in (*_path_aliases(yaml_path), preset.name):
                name_by_path_alias[alias] = preset.name
            disabled.discard(preset.name)

    names = sorted(
        (name for name in by_name if name not in disabled),
        key=lambda name: (by_name[name].status != "calibrated", name),
    )
    return MeasurementProfilePresetReading(
        presets=tuple(by_name[name] for name in names),
        unreadable=tuple(unreadable),
    )


_REPORTED_UNREADABLE: set[tuple[Path, str]] = set()


def report_unreadable_measurement_profile_presets(
    unreadable: Iterable[UnreadablePresetFile],
    *,
    stream: TextIO | None = None,
) -> None:
    """Say on stderr, once per process, which preset files were left out.

    For a caller with no surface of its own to show the problem on: a
    command-line verb, or a measurement step that reads the presets only to
    label a profile. Each file is named once however often the presets are
    re-read, so a run that reads them per field does not repeat itself.
    """

    target = stream if stream is not None else sys.stderr
    for problem in unreadable:
        key = (problem.path, problem.reason)
        if key in _REPORTED_UNREADABLE:
            continue
        _REPORTED_UNREADABLE.add(key)
        target.write(f"ciliascope: {problem.sentence()}\n")
    target.flush()


def resolve_packaged_measurement_profile_preset(
    profile_id: str,
) -> MeasurementProfilePreset:
    """Return the packaged preset named ``profile_id``, ignoring the overlays.

    The overlay layers exist so a lab can substitute its own estimator picks
    for interactive work. A training run does the opposite: it has to record a
    profile that means the same thing to whoever reads the run later, and a
    user-directory file that happens to share a name would silently change what
    a reported measurement error is an error in. Reading only the packaged
    layer makes the profile a property of the source revision, which is already
    recorded alongside the run.

    Raises ``KeyError`` naming the packaged presets when the id matches none of
    them, because a mistyped id must not fall through to a default profile.
    """

    presets = load_measurement_profile_presets(user_dir=None, lab_dir=None)
    for preset in presets:
        if preset.name == profile_id:
            return preset
    raise KeyError(
        f"no packaged measurement profile is named {profile_id!r}; the packaged "
        f"presets are {sorted(preset.name for preset in presets)}"
    )


def _resolve_layer_file(
    value: Path | None | object,
    *,
    root: Path | None,
    filename: str,
) -> Path | None:
    if value is _DEFAULT:
        candidate = None if root is None else root / filename
    elif value is None:
        return None
    else:
        candidate = Path(value) / filename if Path(value).is_dir() else Path(value)
    return candidate if candidate is not None and candidate.is_file() else None


def load_cohort_patterns(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> tuple[CohortPatternSpec, ...]:
    """Load cohort folder-name patterns from built-in, user, and lab layers."""
    builtin = _resolve_layer_file(
        builtin_dir, root=_builtin_root(), filename="cohort_patterns.yaml"
    )
    user = _resolve_layer_file(
        user_dir, root=_user_root(), filename="cohort_patterns.yaml"
    )
    lab = _resolve_layer_file(lab_dir, root=_lab_root(), filename="cohort_patterns.yaml")

    by_name: dict[str, CohortPatternSpec] = {}
    order: list[str] = []
    for layer_file in (p for p in (builtin, user, lab) if p is not None):
        try:
            patterns = load_cohort_patterns_yaml(layer_file)
        except KnowledgeSchemaError as err:
            raise KnowledgePackError(f"{layer_file}: {err}") from err
        for pattern in patterns:
            if pattern.name not in by_name:
                order.append(pattern.name)
            by_name[pattern.name] = pattern
    return tuple(by_name[name] for name in order)


def load_sample_id_patterns(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> tuple[SampleIdPatternSpec, ...]:
    """Load sample-id patterns from built-in, user, and lab layers.

    These recipes read split metadata out of a canonical sample id and are
    lab conventions, so nothing is packaged: only a user or lab overlay
    supplies a ``sample_id_patterns.yaml``. With no overlay present the
    result is empty and :func:`parse_sample_id` matches nothing.
    """
    builtin = _resolve_layer_file(
        builtin_dir, root=_builtin_root(), filename="sample_id_patterns.yaml"
    )
    user = _resolve_layer_file(
        user_dir, root=_user_root(), filename="sample_id_patterns.yaml"
    )
    lab = _resolve_layer_file(
        lab_dir, root=_lab_root(), filename="sample_id_patterns.yaml"
    )

    by_name: dict[str, SampleIdPatternSpec] = {}
    order: list[str] = []
    for layer_file in (p for p in (builtin, user, lab) if p is not None):
        try:
            patterns = load_sample_id_patterns_yaml(layer_file)
        except KnowledgeSchemaError as err:
            raise KnowledgePackError(f"{layer_file}: {err}") from err
        for pattern in patterns:
            if pattern.name not in by_name:
                order.append(pattern.name)
            by_name[pattern.name] = pattern
    return tuple(by_name[name] for name in order)


def load_pixel_size_catalog(
    *,
    builtin_dir: Path | None | object = _DEFAULT,
    user_dir: Path | None | object = _DEFAULT,
    lab_dir: Path | None | object = _DEFAULT,
) -> tuple[PixelSizeCatalogEntry, ...]:
    """Load the typical pixel sizes from built-in, user, and lab layers."""
    builtin = _resolve_layer_file(
        builtin_dir, root=_builtin_root(), filename="pixel_size_catalog.yaml"
    )
    user = _resolve_layer_file(
        user_dir, root=_user_root(), filename="pixel_size_catalog.yaml"
    )
    lab = _resolve_layer_file(
        lab_dir, root=_lab_root(), filename="pixel_size_catalog.yaml"
    )

    by_value: dict[float, PixelSizeCatalogEntry] = {}
    order: list[float] = []
    for layer_file in (p for p in (builtin, user, lab) if p is not None):
        try:
            entries = load_pixel_size_catalog_yaml(layer_file)
        except KnowledgeSchemaError as err:
            raise KnowledgePackError(f"{layer_file}: {err}") from err
        for entry in entries:
            if entry.pixel_size_um not in by_value:
                order.append(entry.pixel_size_um)
            by_value[entry.pixel_size_um] = entry
    return tuple(by_value[value] for value in order)
