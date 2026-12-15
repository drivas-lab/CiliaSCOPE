"""User preferences in ~/.ciliascope/annotator.yaml. Keep one backup generation and
require an explicit reset if neither copy parses.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from ciliascope.contracts.cilium_detection_bounds import (
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
)
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.preferences.workspace_layout import (
    WorkspaceLayoutPlan,
    is_install_root,
    plan_workspace_layout,
)
from ciliascope.errors import os_error_in_words
from ciliascope.io.source.channel_conventions import ChannelConvention
from ciliascope.knowledge.marker_display import (
    GAMMA_MAX,
    GAMMA_MIN,
)
from ciliascope.preferences.preferences_model import (
    CILIUM_FILTER_LENGTH_DECIMALS,
    CILIUM_FILTER_MAX_LENGTH_RANGE_UM,
    CILIUM_FILTER_MAX_MEAN_INTENSITY,
    CILIUM_FILTER_MIN_LENGTH_RANGE_UM,
    CILIUM_FILTER_MIN_AREA_RANGE_UM2,
    CILIUM_FILTER_MIN_ASPECT_RANGE,
    CILIUM_FILTER_MIN_MAJOR_RANGE_UM,
    CILIUM_FILTER_THRESHOLD_NAMES,
    NUCLEUS_FILTER_MAX_DIAMETER_RANGE_UM,
    NUCLEUS_FILTER_MIN_DIAMETER_RANGE_UM,
    NUCLEUS_INFERENCE_DIAMETER_RANGE_UM,
    CiliumFilterThresholds,
    UserPreferences,
)
from ciliascope.state.session_signals import SessionSignals
from ciliascope.io.atomic import atomic_write_bytes
from ciliascope.io.workspace.ciliaml_workspace import is_unconverted_ciliaml_workspace
from ciliascope.io.yaml_files import parse_yaml, write_yaml

_SYNTHETIC_ACTIVE_CONVENTION_NAMES = frozenset({"Detect from filenames"})

# Under the core's "ciliascope" logger tree. In the plugin the session log
# records that tree, so a preferences file that fails to parse is recorded in
# the session log a bug report bundles; a headless caller with no logging set
# up gets ordinary stderr warnings instead of a session log file opened on
# its behalf.
_LOGGER = logging.getLogger(__name__)


class PreferencesCorruptedError(RuntimeError):
    """Both the main and backup preferences files are unreadable."""


@dataclass(frozen=True)
class PreferencesReset:
    """Outcome of resetting a corrupt preferences file: fresh defaults, the
    ``.broken-<utc>`` path (or ``None``), and any rename error.

    When ``rename_error`` is set, the corrupt file remains in place and the next save
    overwrites it without a backup.
    """

    preferences: UserPreferences
    broken_path: Path | None
    rename_error: str | None

    def notice(self) -> str:
        """Plain-language status for the annotator."""

        if self.rename_error is not None:
            return (
                "Preferences file was corrupt and defaults are in use, but it "
                f"could not be renamed aside ({self.rename_error}); move or "
                "copy it before changing any setting, or it will be overwritten."
            )
        return (
            "Preferences file was corrupt and reset to defaults; "
            "the prior file was renamed with a .broken-<utc> suffix "
            "for manual inspection."
        )


@dataclass(frozen=True)
class StartupWorkspaceResolution:
    """Resolved startup workspace plus rewritten preferences."""

    workspace_root: Path
    package_export_root_override: Path | None
    preferences: UserPreferences
    startup_notice: str | None
    # The workspace folder the preferences record, when it could not be
    # reached at start-up and this run uses the default workspace instead.
    unreachable_workspace_root: Path | None = None


# Serializes every writer to the single ``annotator.yaml`` file so a
# load -> replace -> save sequence cannot interleave with another writer and
# silently drop one caller's change. Reentrant because the writers nest
# (``update_and_save_preferences`` and ``PreferenceStore.mutate`` both call
# ``save_user_preferences`` while holding it), and one process owns the file.
_PREFERENCES_WRITE_LOCK = threading.RLock()


def _normalize_active_convention_name(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    name = value.strip()
    if not name or name in _SYNTHETIC_ACTIVE_CONVENTION_NAMES:
        return None
    return name


def _default_preferences_path() -> Path:
    return Path.home() / ".ciliascope" / "annotator.yaml"


_EntryValue = TypeVar("_EntryValue")


def _parse_keyed_entries(
    raw: object,
    *,
    key: str,
    parse_value: Callable[[dict], _EntryValue | None],
) -> tuple[tuple[str, _EntryValue], ...]:
    """Parse a YAML list of mappings keyed by a stripped non-empty string field, keeping
    the first valid entry per key and dropping malformed entries so stale files
    cannot block loading.
    """

    if not isinstance(raw, list):
        return ()
    parsed: list[tuple[str, _EntryValue]] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = entry.get(key)
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name in seen:
            continue
        value = parse_value(entry)
        if value is None:
            continue
        parsed.append((name, value))
        seen.add(name)
    return tuple(parsed)


def _parse_channel_marker_colors(
    raw: object,
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Parse ``{marker_id, rgb}`` entries with three ``[0.0, 1.0]`` floats, preserving
    ``marker_id`` verbatim and dropping invalid entries so unknown markers fall back
    to the marker library's default LUT.
    """

    def parse_rgb(entry: dict) -> tuple[float, float, float] | None:
        rgb_raw = entry.get("rgb")
        if not isinstance(rgb_raw, (list, tuple)) or len(rgb_raw) != 3:
            return None
        try:
            rgb = tuple(float(component) for component in rgb_raw)
        except (TypeError, ValueError):
            return None
        if not all(0.0 <= component <= 1.0 for component in rgb):
            return None
        return rgb

    return _parse_keyed_entries(raw, key="marker_id", parse_value=parse_rgb)


def _parse_channel_marker_gamma(
    raw: object,
) -> tuple[tuple[str, float], ...]:
    """Parse ``{marker_id, gamma}`` entries, dropping NaN or values outside
    [:data:`GAMMA_MIN`, :data:`GAMMA_MAX`].
    """

    def parse_gamma(entry: dict) -> float | None:
        try:
            gamma = float(entry.get("gamma"))
        except (TypeError, ValueError):
            return None
        if not (gamma == gamma):  # NaN
            return None
        if gamma < GAMMA_MIN or gamma > GAMMA_MAX:
            return None
        return gamma

    return _parse_keyed_entries(raw, key="marker_id", parse_value=parse_gamma)


def _parse_channel_marker_contrast_percentiles(
    raw: object,
) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Parse ``{marker_id, low, high}`` entries, dropping NaN, inverted (``high <=
    low``), or out-of-``[0, 100]`` percentile pairs.
    """

    def parse_percentiles(entry: dict) -> tuple[float, float] | None:
        try:
            lo = float(entry.get("low"))
            hi = float(entry.get("high"))
        except (TypeError, ValueError):
            return None
        if not (lo == lo and hi == hi):
            return None
        if lo < 0.0 or hi > 100.0 or hi <= lo:
            return None
        return (lo, hi)

    return _parse_keyed_entries(
        raw, key="marker_id", parse_value=parse_percentiles
    )


def _parse_string_tuple(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    values: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            continue
        value = entry.strip()
        if value in seen:
            continue
        values.append(value)
        seen.add(value)
    return tuple(values)


def _parse_pattern_registry(raw: object) -> tuple[tuple[str, str], ...]:
    """Coerce a Settings pattern registry into ordered ``(name, regex)`` pairs."""

    if not isinstance(raw, list):
        return ()
    patterns: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        regex = entry.get("regex")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(regex, str) or not regex.strip():
            continue
        name = name.strip()
        if name in seen:
            continue
        patterns.append((name, regex.strip()))
        seen.add(name)
    return tuple(patterns)


def _parse_packed_channel_bindings(
    raw: object,
) -> tuple[
    tuple[tuple[str, tuple[tuple[int, str], ...]], ...],
    tuple[tuple[str, int], ...],
]:
    """Parse ``{signature, bindings, cilium_model_channel?}`` entries into sorted
    ``(index, marker_id)`` tuples and optional named cilium-model planes, dropping
    malformed entries or planes absent from an entry's declared indices.
    """

    if not isinstance(raw, list):
        return (), ()
    result: list[tuple[str, tuple[tuple[int, str], ...]]] = []
    named_planes: list[tuple[str, int]] = []
    seen_signatures: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        signature = entry.get("signature")
        if not isinstance(signature, str) or not signature.strip():
            continue
        signature = signature.strip()
        if signature in seen_signatures:
            continue
        bindings_raw = entry.get("bindings")
        if not isinstance(bindings_raw, dict):
            continue
        index_pairs: list[tuple[int, str]] = []
        for index, marker_id in bindings_raw.items():
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                continue
            if not isinstance(marker_id, str) or not marker_id.strip():
                continue
            index_pairs.append((index, marker_id.strip()))
        if not index_pairs:
            continue
        result.append((signature, tuple(sorted(index_pairs))))
        seen_signatures.add(signature)
        named = entry.get("cilium_model_channel")
        if (
            isinstance(named, int)
            and not isinstance(named, bool)
            and named in {index for index, _marker in index_pairs}
        ):
            named_planes.append((signature, named))
    return tuple(result), tuple(named_planes)


_N = TypeVar("_N", int, float)


def _number(raw: object, cast: Callable[[object], _N]) -> _N | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return None


def _positive_float(raw: object) -> float | None:
    value = _number(raw, float)
    return value if value is not None and value > 0.0 else None


def _positive_int(raw: object) -> int | None:
    value = _number(raw, int)
    return value if value is not None and value > 0 else None


def _within(low: float, high: float) -> Callable[[object], float | None]:
    """Return a float parser accepting ``[low, high]`` inclusively and returning
    ``None`` for non-numeric or out-of-range values rather than clamping.
    Out-of-range values are reported at startup by
    :func:`out_of_range_find_objects_settings_notice`.
    """

    def read(raw: object) -> float | None:
        value = _number(raw, float)
        return value if value is not None and low <= value <= high else None

    return read


def _outside(raw: object, bounds: tuple[float, float]) -> bool:
    """Whether ``raw`` is a number that :func:`_within` refuses for ``bounds``."""

    value = _number(raw, float)
    if value is None:
        return False
    low, high = bounds
    return not low <= value <= high


def _nonempty_text(raw: object) -> str | None:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _named_lab(raw: object) -> str | None:
    """A remembered sending lab, or ``None`` for an absent, blank or placeholder one."""

    from ciliascope.contracts.provenance import named_source_lab

    return named_source_lab(raw) if isinstance(raw, str) else None


def _optional_flag(raw: object) -> bool | None:
    return raw if isinstance(raw, bool) else None


# The Find objects numbers whose controls have a smallest and a largest
# value: (key, the name the panel gives the control, unit, range). The
# nucleus numbers are top-level settings; the cilium thresholds are kept in
# each entry of ``cilium_filter_thresholds_by_model``.
_SettingRange = tuple[str, str, str, tuple[float, float]]
_NUCLEUS_SETTING_RANGES: tuple[_SettingRange, ...] = (
    (
        "nucleus_inference_diameter_um",
        "nucleus diameter",
        " µm",
        NUCLEUS_INFERENCE_DIAMETER_RANGE_UM,
    ),
    (
        "nucleus_filter_min_diameter_um",
        "nucleus min diameter",
        " µm",
        NUCLEUS_FILTER_MIN_DIAMETER_RANGE_UM,
    ),
    (
        "nucleus_filter_max_diameter_um",
        "nucleus max diameter",
        " µm",
        NUCLEUS_FILTER_MAX_DIAMETER_RANGE_UM,
    ),
)
_CILIUM_THRESHOLD_RANGES: tuple[_SettingRange, ...] = (
    ("min_major_diameter_um", "major axis under", " µm", CILIUM_FILTER_MIN_MAJOR_RANGE_UM),
    ("min_aspect_ratio", "aspect ratio under", "", CILIUM_FILTER_MIN_ASPECT_RANGE),
    ("min_object_area_um2", "min object area", " µm²", CILIUM_FILTER_MIN_AREA_RANGE_UM2),
    # Zero is a threshold here (keep every object), not an absent setting.
    (
        "min_mean_intensity",
        "min mean intensity",
        "",
        (0.0, CILIUM_FILTER_MAX_MEAN_INTENSITY),
    ),
    # As is a zero length floor.
    (
        "min_cilium_length_um",
        "min cilium length",
        " µm",
        CILIUM_FILTER_MIN_LENGTH_RANGE_UM,
    ),
    (
        "max_cilium_length_um",
        "max cilium length",
        " µm",
        CILIUM_FILTER_MAX_LENGTH_RANGE_UM,
    ),
)
_READ_NUCLEUS_SETTING = {
    key: _within(*bounds) for key, _label, _unit, bounds in _NUCLEUS_SETTING_RANGES
}


# Optional scalar preferences in file order: (field, parse, write). A value
# parses to ``None`` when missing or unusable, and is written, through
# ``write``, only when set; a flag set to ``False`` is written, since it is a
# choice that differs from an unset flag's built-in default.
_OPTIONAL_SCALAR_FIELDS: tuple[
    tuple[str, Callable[[object], object], Callable[[object], object]], ...
] = (
    (
        "nucleus_inference_diameter_um",
        _READ_NUCLEUS_SETTING["nucleus_inference_diameter_um"],
        float,
    ),
    ("nucleus_inference_auto_diameter", _optional_flag, bool),
    (
        "nucleus_filter_min_diameter_um",
        _READ_NUCLEUS_SETTING["nucleus_filter_min_diameter_um"],
        float,
    ),
    (
        "nucleus_filter_max_diameter_um",
        _READ_NUCLEUS_SETTING["nucleus_filter_max_diameter_um"],
        float,
    ),
    ("nucleus_wrap_radius_px", _positive_int, int),
    ("cilium_brush_size_um", _positive_float, float),
    ("nucleus_brush_size_um", _positive_float, float),
    ("workspace_root", _nonempty_text, str),
    ("measurement_output_dir", _nonempty_text, str),
    ("package_export_root_override", _nonempty_text, str),
    ("source_lab", _named_lab, str),
)


# How each cilium-filter threshold is read: the range of the Find objects
# panel control that sets it.
def _to_the_length_controls(
    read: Callable[[object], float | None],
) -> Callable[[object], float | None]:
    """A length-bound reader whose value is brought to the decimals its control shows."""

    def read_rounded(raw: object) -> float | None:
        value = read(raw)
        return None if value is None else round(value, CILIUM_FILTER_LENGTH_DECIMALS)

    return read_rounded


_CILIUM_LENGTH_BOUND_NAMES = frozenset({"min_cilium_length_um", "max_cilium_length_um"})
_CILIUM_FILTER_THRESHOLD_READERS: dict[str, Callable[[object], float | None]] = {
    key: (
        _to_the_length_controls(_within(*bounds))
        if key in _CILIUM_LENGTH_BOUND_NAMES
        else _within(*bounds)
    )
    for key, _label, _unit, bounds in _CILIUM_THRESHOLD_RANGES
}


def _parse_cilium_filter_thresholds_by_model(
    raw: object,
) -> tuple[tuple[str, CiliumFilterThresholds], ...]:
    """Parse per-``model_id`` cilium filter thresholds sorted by model ID, dropping
    unreadable thresholds and empty entries.

    Length bounds are rounded to control decimals and both cleared when the effective
    span (using documented defaults for an unset bound) has ``max <= min``.
    """

    def parse_thresholds(entry: dict) -> CiliumFilterThresholds | None:
        thresholds = CiliumFilterThresholds(
            **{
                name: read(entry.get(name))
                for name, read in _CILIUM_FILTER_THRESHOLD_READERS.items()
            }
        )
        floor = thresholds.min_cilium_length_um
        ceiling = thresholds.max_cilium_length_um
        if floor is not None or ceiling is not None:
            floor = MINIMUM_CILIUM_LENGTH_UM if floor is None else floor
            ceiling = MAXIMUM_CILIUM_LENGTH_UM if ceiling is None else ceiling
            if ceiling <= floor:
                thresholds = replace(
                    thresholds, min_cilium_length_um=None, max_cilium_length_um=None
                )
        return None if thresholds.is_empty() else thresholds

    return tuple(
        sorted(_parse_keyed_entries(raw, key="model_id", parse_value=parse_thresholds))
    )


# Reading the preferences file never rewrites it, so a notice about what the
# file holds comes back at each start until something saves the preferences.
_UNTIL_SAVED = "This notice is given at each start until the preferences are next saved."


def out_of_range_find_objects_settings_notice(data: Mapping[str, object]) -> str | None:
    """Build a startup notice naming any raw Find objects nucleus settings or per-model
    cilium thresholds outside control bounds, or cilium length spans with ``max <=
    min`` (using documented defaults for unset bounds). Returns ``None`` when all
    numeric entries are valid.
    """

    stated = []
    for key, label, unit, bounds in _NUCLEUS_SETTING_RANGES:
        if _outside(data.get(key), bounds):
            stated.append(_out_of_range_words(data[key], label, unit, bounds))
    entries = data.get("cilium_filter_thresholds_by_model")
    for entry in entries if isinstance(entries, list) else ():
        model_id = entry.get("model_id") if isinstance(entry, Mapping) else None
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        for key, label, unit, bounds in _CILIUM_THRESHOLD_RANGES:
            if _outside(entry.get(key), bounds):
                stated.append(
                    _out_of_range_words(
                        entry[key],
                        label,
                        unit,
                        bounds,
                        kept_for=f" for cilium model {model_id.strip()}",
                    )
                )
        floor = _CILIUM_FILTER_THRESHOLD_READERS["min_cilium_length_um"](
            entry.get("min_cilium_length_um")
        )
        ceiling = _CILIUM_FILTER_THRESHOLD_READERS["max_cilium_length_um"](
            entry.get("max_cilium_length_um")
        )
        if floor is not None or ceiling is not None:
            floor = MINIMUM_CILIUM_LENGTH_UM if floor is None else floor
            ceiling = MAXIMUM_CILIUM_LENGTH_UM if ceiling is None else ceiling
            if ceiling <= floor:
                stated.append(
                    f"max cilium length {ceiling:g} µm not above min cilium length "
                    f"{floor:g} µm for cilium model {model_id.strip()}"
                )
    if not stated:
        return None
    return (
        "The preferences file holds Find objects settings outside the range their "
        f"controls accept: {'; '.join(stated)}. These are not used; set them again in "
        f"Find objects. {_UNTIL_SAVED}"
    )


def _out_of_range_words(
    raw: object,
    label: str,
    unit: str,
    bounds: tuple[float, float],
    *,
    kept_for: str = "",
) -> str:
    low, high = bounds
    return f"{label} {float(raw):g}{unit}{kept_for} (accepted {low:g} to {high:g}{unit})"


def _parse_preferences_dict(data: dict) -> UserPreferences:
    """Coerce a raw YAML mapping into a ``UserPreferences`` instance.

    Raises ``ValueError`` if ``data`` is not a dict.
    """
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping, got {type(data).__name__}")

    identity_raw = data.get("annotator_identity")
    identity: str | None
    if identity_raw is None:
        identity = None
    else:
        identity_text = str(identity_raw).strip()
        if is_unacceptable_annotator_identity(identity_text):
            identity = None
        else:
            identity = identity_text

    nucleus_profile_raw = data.get("nucleus_profile_id")
    nucleus_profile_id: str | None
    if nucleus_profile_raw is None:
        nucleus_profile_id = None
    else:
        nucleus_profile_id = str(nucleus_profile_raw).strip() or None

    cilium_profile_raw = data.get("cilium_profile_id")
    cilium_profile_id: str | None
    if cilium_profile_raw is None:
        cilium_profile_id = None
    else:
        cilium_profile_id = str(cilium_profile_raw).strip() or None

    optional_scalars = {
        name: parse(data.get(name))
        for name, parse, _write in _OPTIONAL_SCALAR_FIELDS
    }
    # The panel never holds a largest nucleus diameter below the smallest:
    # it raises the largest to the smallest, and so does the reader.
    smallest = optional_scalars["nucleus_filter_min_diameter_um"]
    largest = optional_scalars["nucleus_filter_max_diameter_um"]
    if smallest is not None and largest is not None and largest < smallest:
        optional_scalars["nucleus_filter_max_diameter_um"] = smallest
    panel_width_px = _positive_int(data.get("annotator_panel_width_px"))

    conventions_raw = data.get("channel_conventions")
    conventions: tuple[ChannelConvention, ...] = ()
    if isinstance(conventions_raw, list):
        parsed = []
        for entry in conventions_raw:
            if isinstance(entry, dict) and "name" in entry:
                try:
                    parsed.append(ChannelConvention.from_dict(entry))
                except (KeyError, TypeError):
                    continue
        conventions = tuple(parsed)
    disabled_raw = data.get("disabled_builtin_conventions")
    disabled_builtin_conventions: frozenset[str] = frozenset()
    if isinstance(disabled_raw, list):
        disabled_builtin_conventions = frozenset(
            str(item) for item in disabled_raw if isinstance(item, str) and item.strip()
        )
    active_convention_name = _normalize_active_convention_name(
        data.get("active_convention_name")
    )

    channel_marker_colors = _parse_channel_marker_colors(
        data.get("channel_marker_colors")
    )
    channel_marker_gamma = _parse_channel_marker_gamma(
        data.get("channel_marker_gamma")
    )
    cilium_filter_thresholds_by_model = _parse_cilium_filter_thresholds_by_model(
        data.get("cilium_filter_thresholds_by_model")
    )
    channel_marker_contrast_percentiles = _parse_channel_marker_contrast_percentiles(
        data.get("channel_marker_contrast_percentiles")
    )
    first_session_tip_dismissed = bool(
        data.get("first_session_tip_dismissed", False)
    )
    cilium_mask_fill_mode = bool(data.get("cilium_mask_fill_mode", False))
    # Default off: the one-cilium-per-nucleus cardinality holds unless the
    # annotator declares a multiciliated object type. The declaration is
    # written onto every exported package, so this value governs authoring
    # only and never decides what a later stage reads.
    allow_multiple_cilia_per_nucleus = bool(
        data.get("allow_multiple_cilia_per_nucleus", False)
    )
    packed_channel_bindings, packed_cilium_model_planes = _parse_packed_channel_bindings(
        data.get("packed_channel_bindings")
    )

    filename_patterns = _parse_pattern_registry(data.get("filename_patterns"))
    folder_patterns = _parse_pattern_registry(data.get("folder_patterns"))
    disabled_builtin_filename_patterns = frozenset(
        _parse_string_tuple(data.get("disabled_builtin_filename_patterns"))
    )
    workspace_chosen = data.get("workspace_chosen") is True

    return UserPreferences(
        annotator_identity=identity,
        nucleus_profile_id=nucleus_profile_id,
        cilium_profile_id=cilium_profile_id,
        **optional_scalars,
        annotator_panel_width_px=panel_width_px,
        channel_conventions=conventions,
        disabled_builtin_conventions=disabled_builtin_conventions,
        active_convention_name=active_convention_name,
        channel_marker_colors=channel_marker_colors,
        channel_marker_gamma=channel_marker_gamma,
        channel_marker_contrast_percentiles=channel_marker_contrast_percentiles,
        cilium_filter_thresholds_by_model=cilium_filter_thresholds_by_model,
        first_session_tip_dismissed=first_session_tip_dismissed,
        cilium_mask_fill_mode=cilium_mask_fill_mode,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        filename_patterns=filename_patterns,
        folder_patterns=folder_patterns,
        disabled_builtin_filename_patterns=disabled_builtin_filename_patterns,
        workspace_chosen=workspace_chosen,
        packed_channel_bindings=packed_channel_bindings,
        packed_cilium_model_planes=packed_cilium_model_planes,
    )


def _try_load_yaml_file(path: Path) -> dict | None:
    """Read and parse a YAML mapping from ``path``, returning ``{}`` for an empty file
    or ``None`` if missing, unreadable, invalid YAML, or not a mapping.
    """
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        data = parse_yaml(text, source=path)
    except Exception:
        return None
    if data is None:
        return {}
    if not isinstance(data, dict):
        return None
    return data


def load_user_preferences() -> UserPreferences:
    """Load ``~/.ciliascope/annotator.yaml``, falling back to ``.bak`` on parse failure,
    or returning defaults if neither file exists. Raises
    :class:`PreferencesCorruptedError` naming both paths when at least one file
    exists and neither parses. Callers must surface the error rather than silently
    resetting identity.
    """
    path = _default_preferences_path()
    bak = path.with_suffix(path.suffix + ".bak")

    data = _try_load_yaml_file(path)
    if data is not None:
        try:
            return _parse_preferences_dict(data)
        except Exception as exc:
            _LOGGER.warning(
                "Failed to parse main preferences file %s; trying backup: %s",
                path,
                exc,
                exc_info=True,
            )

    # Main file missing or unreadable: try the backup.
    bak_data = _try_load_yaml_file(bak)
    if bak_data is not None:
        try:
            return _parse_preferences_dict(bak_data)
        except Exception as exc:
            _LOGGER.warning(
                "Failed to parse backup preferences file %s: %s",
                bak,
                exc,
                exc_info=True,
            )

    # Neither file was readable.
    if path.exists() or bak.exists():
        # At least one file exists but neither parsed: corruption.
        raise PreferencesCorruptedError(
            f"Preferences file corrupted.\n"
            f"  Main: {path}\n"
            f"  Backup: {bak}\n"
            f"Restore {path} manually from the .bak file, OR rename it to "
            f"{path}.broken to reset preferences. Resetting will lose annotator "
            f"identity; the reset event will be recorded in the workspace "
            f"audit log."
        )

    # Neither file exists at all: first launch.
    return UserPreferences()


def _write_preferences_file(path: Path, payload: dict) -> None:
    """Atomically replace ``path`` with the YAML payload, then atomically write the
    prior bytes to ``<path>.bak``. Save failures raise an ``OSError`` naming ``path``
    (not the temp file) and leave the existing file and backup intact. Backup write
    failures are logged without failing the save.
    """

    previous = path.read_bytes() if path.exists() else None
    try:
        write_yaml(path, payload)
    except OSError as exc:
        if exc.errno is None:
            raise
        raise type(exc)(exc.errno, exc.strerror, str(path)) from exc
    if previous is not None:
        backup = path.with_suffix(path.suffix + ".bak")
        try:
            atomic_write_bytes(backup, previous)
        except OSError as exc:
            _LOGGER.warning(
                "Saved preferences to %s but could not update its backup %s: %s",
                path,
                backup,
                exc,
            )


def save_user_preferences(prefs: UserPreferences) -> None:
    if prefs.annotator_identity is not None:
        from ciliascope.preferences.annotator_copy import (
            annotator_identity_problem,
        )

        identity_problem = annotator_identity_problem(prefs.annotator_identity)
        if identity_problem is not None:
            raise ValueError(identity_problem)
    path = _default_preferences_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "annotator_identity": prefs.annotator_identity,
        "nucleus_profile_id": prefs.nucleus_profile_id,
        "cilium_profile_id": prefs.cilium_profile_id,
        "annotator_panel_width_px": prefs.annotator_panel_width_px,
        "first_session_tip_dismissed": prefs.first_session_tip_dismissed,
        "cilium_mask_fill_mode": prefs.cilium_mask_fill_mode,
        "allow_multiple_cilia_per_nucleus": (
            prefs.allow_multiple_cilia_per_nucleus
        ),
    }
    for name, _parse, write in _OPTIONAL_SCALAR_FIELDS:
        value = getattr(prefs, name)
        if value is None:
            continue
        payload[name] = write(value)
    if prefs.filename_patterns:
        payload["filename_patterns"] = [
            {"name": name, "regex": regex}
            for name, regex in prefs.filename_patterns
        ]
    if prefs.folder_patterns:
        payload["folder_patterns"] = [
            {"name": name, "regex": regex}
            for name, regex in prefs.folder_patterns
        ]
    if prefs.disabled_builtin_filename_patterns:
        payload["disabled_builtin_filename_patterns"] = sorted(
            prefs.disabled_builtin_filename_patterns
        )
    if prefs.workspace_chosen:
        payload["workspace_chosen"] = True
    if prefs.packed_channel_bindings:
        named_planes = dict(prefs.packed_cilium_model_planes)
        payload["packed_channel_bindings"] = [
            {
                "signature": signature,
                "bindings": {index: marker_id for index, marker_id in index_pairs},
                **(
                    {"cilium_model_channel": named_planes[signature]}
                    if signature in named_planes
                    else {}
                ),
            }
            for signature, index_pairs in prefs.packed_channel_bindings
        ]
    if prefs.channel_conventions:
        payload["channel_conventions"] = [
            c.to_dict() for c in prefs.channel_conventions
            if not c.builtin  # built-ins are in the code; don't persist them
        ]
    if prefs.disabled_builtin_conventions:
        payload["disabled_builtin_conventions"] = sorted(
            prefs.disabled_builtin_conventions
        )
    active_convention_name = _normalize_active_convention_name(
        prefs.active_convention_name
    )
    if active_convention_name is not None:
        payload["active_convention_name"] = active_convention_name
    if prefs.channel_marker_colors:
        payload["channel_marker_colors"] = [
            {
                "marker_id": marker_id,
                "rgb": [float(rgb[0]), float(rgb[1]), float(rgb[2])],
            }
            for marker_id, rgb in prefs.channel_marker_colors
        ]
    if prefs.cilium_filter_thresholds_by_model:
        payload["cilium_filter_thresholds_by_model"] = [
            {"model_id": model_id, **thresholds.set_values()}
            for model_id, thresholds in prefs.cilium_filter_thresholds_by_model
        ]
    if prefs.channel_marker_gamma:
        payload["channel_marker_gamma"] = [
            {"marker_id": marker_id, "gamma": float(gamma)}
            for marker_id, gamma in prefs.channel_marker_gamma
        ]
    if prefs.channel_marker_contrast_percentiles:
        payload["channel_marker_contrast_percentiles"] = [
            {
                "marker_id": marker_id,
                "low": float(pair[0]),
                "high": float(pair[1]),
            }
            for marker_id, pair in prefs.channel_marker_contrast_percentiles
        ]
    # Serialize the file write so a standalone save cannot land inside another
    # writer's load -> replace -> save critical section. Reentrant: a save
    # nested inside ``update_and_save_preferences`` already holds this lock.
    with _PREFERENCES_WRITE_LOCK:
        _write_preferences_file(path, payload)


def _detected_install_root() -> Path | None:
    """Return the annotator install directory this plugin runs from, if any."""

    # Imported at call time so the lookup goes through the updater module each
    # time: the test isolation fixture patches the resolver there to keep a
    # test's workspace out of the source tree, and a module-scope import would
    # have bound the unpatched function before the fixture ran.
    from ciliascope.distribution.update.updater import resolve_install_root

    install_candidate = resolve_install_root()
    return install_candidate if is_install_root(install_candidate) else None


def reset_corrupt_preferences_at_startup(
    explicit_workspace_root: str | Path | None,
    *,
    home: Path | None = None,
) -> PreferencesReset:
    """Reset corrupt preferences on launch. Record the reset in the explicit or default
    workspace because the saved location is unreadable.
    """

    user_home = Path(home).expanduser() if home is not None else Path.home()
    plan = plan_workspace_layout(
        explicit_workspace_root=(
            Path(explicit_workspace_root) if explicit_workspace_root is not None else None
        ),
        persisted_workspace_root=None,
        install_root=_detected_install_root(),
        home=user_home,
    )
    return reset_preferences_after_corrupt(plan.workspace_root)


def _ciliaml_folder_in_the_way(plan: WorkspaceLayoutPlan) -> Path | None:
    """Return the nearest existing ancestor at or above ``plan.workspace_root`` if it is
    an unconverted CiliaML workspace that creating the workspace would modify, else
    ``None``.
    """

    place = plan.workspace_root
    while not place.exists() and place.parent != place:
        place = place.parent
    return place if is_unconverted_ciliaml_workspace(place) else None


def _leaving_ciliaml_untouched(plan: WorkspaceLayoutPlan) -> tuple[WorkspaceLayoutPlan, bool]:
    """Return ``(plan, False)`` unchanged, or redirect ``plan.workspace_root`` to an
    obstructing unconverted CiliaML folder with ``True`` so startup creates nothing
    inside it and the dock can refuse it.
    """

    in_the_way = _ciliaml_folder_in_the_way(plan)
    if in_the_way is None:
        return plan, False
    return replace(plan, workspace_root=in_the_way), True


def resolve_startup_workspace(
    *,
    explicit_workspace_root: str | Path | None,
    preferences: UserPreferences | None = None,
    home: Path | None = None,
    create_default_workspace: bool = True,
) -> StartupWorkspaceResolution:
    """Avoid creating directories in unconverted CiliaML workspaces. An unreachable
    explicit root raises OSError. If the saved root is unreachable, use the default
    for this run without changing the preference. Report fallbacks and out-of-range
    Find objects settings at startup.
    """

    prefs = preferences if preferences is not None else load_user_preferences()
    user_home = Path(home).expanduser() if home is not None else Path.home()
    # Read before any save below, which would leave the unused values out.
    preferences_file = _try_load_yaml_file(
        user_home / ".ciliascope" / "annotator.yaml"
        if home is not None
        else _default_preferences_path()
    )
    out_of_range_notice = (
        None
        if preferences_file is None
        else out_of_range_find_objects_settings_notice(preferences_file)
    )
    preference_file_notices = [] if out_of_range_notice is None else [out_of_range_notice]
    persisted_root = Path(prefs.workspace_root) if prefs.workspace_root else None
    explicit_root = (
        Path(explicit_workspace_root)
        if explicit_workspace_root is not None
        else None
    )
    plan = plan_workspace_layout(
        explicit_workspace_root=explicit_root,
        persisted_workspace_root=persisted_root,
        install_root=_detected_install_root(),
        home=user_home,
    )
    unreachable_root: Path | None = None
    plan, on_ciliaml_folder = _leaving_ciliaml_untouched(plan)
    defer_default = (
        not create_default_workspace
        and explicit_root is None
        and persisted_root is None
        and not plan.workspace_root.exists()
    )
    # Reachability is decided by creating the workspace folder.
    try:
        if not defer_default:
            plan.workspace_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        if explicit_root is not None or persisted_root is None:
            raise
        unreachable_root = plan.workspace_root
        # The default workspace stands in for this run only.
        plan, on_ciliaml_folder = _leaving_ciliaml_untouched(
            plan_workspace_layout(
                explicit_workspace_root=None,
                persisted_workspace_root=None,
                install_root=_detected_install_root(),
                home=user_home,
            )
        )
        # While the person has still to choose the workspace folder, nothing
        # opens and nothing is written, so the stand-in is not created.
        defer_default = not create_default_workspace
        if not defer_default:
            plan.workspace_root.mkdir(parents=True, exist_ok=True)
    persist_workspace_root = (
        not defer_default
        and explicit_root is None
        and unreachable_root is None
        and not on_ciliaml_folder
    )
    rewritten = (
        replace(prefs, workspace_root=str(plan.workspace_root))
        if persist_workspace_root
        else prefs
    )
    if (
        prefs.workspace_root
        and rewritten.workspace_root
        and Path(prefs.workspace_root) == Path(rewritten.workspace_root)
    ):
        # The same folder written another way (the other slash, a trailing
        # separator) is not a change, and the file is not rewritten for it.
        rewritten = replace(rewritten, workspace_root=prefs.workspace_root)
    save_failure_notice = None
    if persist_workspace_root and rewritten != prefs:
        try:
            save_user_preferences(rewritten)
        except OSError as exc:
            # A read-only or networked home can reject the preference write.
            # Launch must not die on that: the running plugin already uses the
            # rewritten in-memory preferences, so the only loss is persistence
            # between runs. Surface that loss rather than crash startup. An
            # explicit user-initiated save (update_and_save_preferences) is a
            # separate path that still raises so the user sees the failure.
            save_failure_notice = (
                f"Could not save preferences to {_default_preferences_path()} "
                f"({os_error_in_words(exc)}), so workspace settings will not persist "
                "between runs."
            )

    package_export_root_override = (
        Path(rewritten.package_export_root_override)
        if rewritten.package_export_root_override is not None
        else None
    )
    notices = []
    if unreachable_root is not None:
        notices.append(
            f"The workspace folder set in Settings, {unreachable_root}, cannot be reached "
            f"(is its drive attached?), so this run uses {plan.workspace_root} instead and "
            "the setting was not changed; attach the drive and start napari again, or "
            "choose a workspace folder in Settings."
        )
    if save_failure_notice is not None:
        notices.append(save_failure_notice)
    notices.extend(preference_file_notices)
    startup_notice = " ".join(notices) if notices else None

    return StartupWorkspaceResolution(
        workspace_root=plan.workspace_root,
        package_export_root_override=package_export_root_override,
        preferences=rewritten,
        startup_notice=startup_notice,
        unreachable_workspace_root=unreachable_root,
    )


# Preference fields that announce a change, in emission order:
# (field, signal name, leading arguments before the old and new values).
_PREFERENCE_SIGNALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("annotator_identity", "annotator_identity_changed", ()),
    ("workspace_root", "workspace_root_changed", ()),
    ("package_export_root_override", "package_export_root_changed", ()),
    ("measurement_output_dir", "measurement_output_dir_changed", ()),
    ("nucleus_profile_id", "nucleus_profile_id_changed", ()),
    ("cilium_profile_id", "cilium_profile_id_changed", ()),
    ("nucleus_inference_diameter_um", "nucleus_diameter_changed", ()),
    (
        "nucleus_inference_auto_diameter",
        "nucleus_inference_auto_diameter_changed",
        (),
    ),
    ("cilium_brush_size_um", "brush_size_um_changed", ("cilium",)),
    ("nucleus_brush_size_um", "brush_size_um_changed", ("nucleus",)),
    ("cilium_mask_fill_mode", "cilium_mask_fill_mode_changed", ()),
    ("channel_conventions", "channel_conventions_changed", ()),
    (
        "disabled_builtin_conventions",
        "builtin_conventions_disabled_changed",
        (),
    ),
    ("active_convention_name", "convention_active_changed", ()),
)


def _emit_preference_signals(
    signals: SessionSignals,
    *,
    old: UserPreferences,
    new: UserPreferences,
) -> None:
    for name, signal_name, leading in _PREFERENCE_SIGNALS:
        old_value = getattr(old, name)
        new_value = getattr(new, name)
        if old_value != new_value:
            getattr(signals, signal_name).emit(*leading, old_value, new_value)

    _emit_cilium_filter_threshold_diffs(
        signals,
        old.cilium_filter_thresholds_dict(),
        new.cilium_filter_thresholds_dict(),
    )
    _emit_channel_marker_signal_diffs(
        signals,
        old.channel_marker_colors_dict(),
        new.channel_marker_colors_dict(),
        "color",
    )
    _emit_channel_marker_signal_diffs(
        signals,
        old.channel_marker_gamma_dict(),
        new.channel_marker_gamma_dict(),
        "gamma",
    )
    _emit_channel_marker_signal_diffs(
        signals,
        old.channel_marker_contrast_percentiles_dict(),
        new.channel_marker_contrast_percentiles_dict(),
        "contrast_percentiles",
    )


def _emit_cilium_filter_threshold_diffs(
    signals: SessionSignals,
    old: dict[str, CiliumFilterThresholds],
    new: dict[str, CiliumFilterThresholds],
) -> None:
    """Emit ``(model_id, threshold name, old, new)`` for each threshold that changed."""

    empty = CiliumFilterThresholds()
    for model_id in sorted(set(old) | set(new)):
        before = old.get(model_id, empty)
        after = new.get(model_id, empty)
        for name in CILIUM_FILTER_THRESHOLD_NAMES:
            if getattr(before, name) != getattr(after, name):
                signals.cilium_filter_defaults_changed.emit(
                    model_id, name, getattr(before, name), getattr(after, name)
                )


def _emit_channel_marker_signal_diffs(
    signals: SessionSignals,
    old: dict[str, object],
    new: dict[str, object],
    field_name: str,
) -> None:
    changed_markers = {
        marker_id
        for marker_id in set(old) | set(new)
        if old.get(marker_id) != new.get(marker_id)
    }
    for marker_id in sorted(changed_markers):
        signals.channel_marker_defaults_changed.emit(
            marker_id, field_name, old.get(marker_id), new.get(marker_id)
        )


def update_and_save_preferences(
    *,
    signals: SessionSignals | None = None,
    **changes,
) -> UserPreferences:
    """Under the module write lock, load preferences, apply ``changes`` (normalizing
    ``active_convention_name``), save atomically, emit change signals if ``signals``
    is provided, and return the updated record.
    """
    with _PREFERENCES_WRITE_LOCK:
        prefs = load_user_preferences()
        if "active_convention_name" in changes:
            changes["active_convention_name"] = _normalize_active_convention_name(
                changes["active_convention_name"]
            )
        updated = replace(prefs, **changes)
        save_user_preferences(updated)
        if signals is not None:
            _emit_preference_signals(signals, old=prefs, new=updated)
        return updated


class PreferenceStore:
    """Session-owned preference snapshot plus serialized persistence."""

    def __init__(
        self,
        preferences: UserPreferences,
        *,
        signals: SessionSignals | None = None,
    ) -> None:
        self._preferences = preferences
        self._signals = signals

    def current(self) -> UserPreferences:
        return self._preferences

    def update(self, **changes: object) -> UserPreferences:
        """Persist changes merged onto the current in-memory snapshot."""

        if "active_convention_name" in changes:
            changes["active_convention_name"] = _normalize_active_convention_name(
                changes["active_convention_name"]
            )

        def apply(prefs: UserPreferences) -> UserPreferences:
            return replace(prefs, **changes)

        return self.mutate(apply)

    def mutate(
        self,
        transform: Callable[[UserPreferences], UserPreferences],
    ) -> UserPreferences:
        """Persist a transformed copy of the current in-memory snapshot."""

        with _PREFERENCES_WRITE_LOCK:
            old = self._preferences
            new = transform(old)
            if new == old:
                return old
            save_user_preferences(new)
            self._preferences = new
            if self._signals is not None:
                _emit_preference_signals(self._signals, old=old, new=new)
            return new


def reset_preferences_after_corrupt(workspace_root: Path | str) -> PreferencesReset:
    """Rename a corrupt ``~/.ciliascope/annotator.yaml`` to ``.broken-<utc>`` for
    inspection, record a ``preferences_reset`` event in
    ``<workspace_root>/audit-events.yaml``, and return fresh defaults with the rename
    outcome. Does not write a new preferences file. Callers must obtain a valid
    annotator identity before saving.
    """
    from datetime import UTC, datetime

    from ciliascope.io.workspace.audit_events import record_event

    workspace_root = Path(workspace_root)
    path = _default_preferences_path()

    # Capture what we can about the corrupt identity before renaming.
    import yaml

    prior_identity: str | None = None
    try:
        text = path.read_text(encoding="utf-8")
        data = parse_yaml(text, source=path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        data = None
    if isinstance(data, dict):
        raw = data.get("annotator_identity")
        if isinstance(raw, str) and raw.strip():
            prior_identity = raw.strip()

    # Rename the corrupt main file; preserve the content for inspection.
    broken_path: Path | None = None
    rename_error: str | None = None
    if path.exists():
        utc_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = path.with_name(path.name + f".broken-{utc_tag}")
        try:
            path.rename(target)
        except OSError as exc:
            rename_error = f"{type(exc).__name__}: {exc}"
        else:
            broken_path = target

    event: dict[str, object] = {
        "event": "preferences_reset",
        "reason": (
            "corrupted_file_rename_failed"
            if rename_error is not None
            else "corrupted_file_renamed_to_broken"
        ),
        "prior_annotator_identity": prior_identity,
        "broken_path": None if broken_path is None else str(broken_path),
    }
    if rename_error is not None:
        event["rename_error"] = rename_error
    record_event(workspace_root, event)
    return PreferencesReset(
        preferences=UserPreferences(),
        broken_path=broken_path,
        rename_error=rename_error,
    )
