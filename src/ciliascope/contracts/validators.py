"""Shared field validators for the contract dataclasses.

Owns the text, number, digest, mapping, key-set, uniqueness and relative-path
checks, the placeholder-rejecting provenance-text helpers, and the
payload-path, pixel-size and metadata-source checks the per-sample package
and training-dataset schemas share. A schema that needs a stricter check
composes these; some schema modules still carry private validators of their
own.

Import direction, which keeps the layer acyclic: the schema modules sit
above, ``validators`` in the middle, ``provenance`` at the leaf. Within the
package this module imports only from ``provenance``; outside it, only the
``InputRefusal`` error type.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from numbers import Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, cast

from ciliascope.errors import InputRefusal

from .provenance import (
    METADATA_SOURCE_VALUES,
    PIXEL_SIZE_SOURCE_VALUES,
    AnnotationLayerStatus,
    is_iso_calendar_date,
    is_placeholder_provenance_text,
)

# --------------------------------------------------------------------------
# Field validators
# --------------------------------------------------------------------------


def require_non_empty_text(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be non-empty")


def require_text(value: object, field_name: str) -> str:
    """Require a strict non-empty string without silent coercion."""

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    require_non_empty_text(value, field_name)
    return value


def require_text_without_control_chars(value: object, field_name: str) -> str:
    """Require a non-empty string that carries no ASCII control characters.

    Use this for values that become a path segment, a filename stem, or
    rendered figure text, where a control character (``ord(char) < 32`` or
    ``ord(char) == 127``) would corrupt the filename or the drawn label. Free
    text that may legitimately carry such characters belongs on
    :func:`require_text`.

    ``TypeError`` for a non-string value, ``ValueError`` for empty content or
    for any control character.
    """

    text = require_text(value, field_name)
    if any(ord(char) < 32 or ord(char) == 127 for char in text):
        raise ValueError(f"{field_name} must not contain control characters")
    return text


def require_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    """Require a mapping, with no further shape contract at this site.

    Use this for any field that must be a mapping but carries no emptiness or
    key rule where it is read. ``TypeError`` for a non-mapping value and
    nothing else; emptiness and key constraints are separate concerns, added
    by composing :func:`require_non_empty_mapping` or a key-validation loop
    on top of this base.
    """

    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value).__name__}")
    return value


def require_non_empty_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    """Require a mapping that contains at least one entry.

    Use this when an empty mapping is meaningless for the field: a metric
    definitions block that declares no metrics, a per-fold metrics block that
    records no measurements. ``TypeError`` for a non-mapping value (from
    :func:`require_mapping`), ``ValueError`` for an empty one.
    """

    mapping = require_mapping(value, field_name)
    if not mapping:
        raise ValueError(f"{field_name} must be non-empty")
    return mapping


def require_string_keyed_mapping(
    value: object,
    field_name: str,
    *,
    non_empty: bool = False,
) -> Mapping[str, Any]:
    """Require a mapping whose every key is a non-empty string.

    Use this where the keys themselves carry meaning downstream code relies
    on being strings: family and sample identifiers in a cohort manifest,
    metric names in an evaluation record. Pass ``non_empty=True`` when the
    mapping must also contain at least one entry.

    ``TypeError`` if the value is not a mapping or if any key is not a string;
    ``ValueError`` if a key is empty or whitespace-only, or if the mapping is
    empty under ``non_empty=True``.
    """

    mapping = (
        require_non_empty_mapping(value, field_name)
        if non_empty
        else require_mapping(value, field_name)
    )
    for key in mapping:
        require_text(key, f"{field_name} key")
    return mapping


def require_present_text(value: object, field_name: str) -> str:
    """Require non-empty text and name absence separately from a wrong type.

    ``require_text`` reports a missing key as ``must be a str, got NoneType``,
    which reads as a type confusion when the real problem is that the payload
    never carried the field. Use this where a mapping lookup may return
    ``None`` and the reader wants the message to say the field is required.
    """

    if value is None:
        raise ValueError(f"{field_name} is required")
    return require_text(value, field_name)


def require_bool(value: object, field_name: str) -> bool:
    """Require a strict ``bool``; ``0`` and ``1`` are refused.

    A YAML field written as ``1`` rather than ``true`` is a writer mistake,
    not a truthy value to coerce, so the integer is rejected outright.
    """

    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def optional_bool(value: object, field_name: str, *, default: bool) -> bool:
    """``default`` when the field is absent (``None``); otherwise a strict ``bool``."""

    if value is None:
        return default
    return require_bool(value, field_name)


def require_int(value: object, field_name: str) -> None:
    """Require a strict ``int`` (rejecting ``bool``, ``str``, ``float``).

    ``bool`` is a subclass of ``int`` in Python, so ``isinstance(True, int)``
    is ``True``; the explicit ``bool`` check excludes it. Silent
    ``int(value)`` coercion at validator boundaries would accept strings
    and integer-valued floats, so the validator rejects them outright.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")


def require_real_number(value: object, field_name: str) -> None:
    """Require a real number (``int`` or ``float``, rejecting ``bool``).

    An ``int`` is accepted where the contract stores a float, because a
    YAML file written by hand states an integer-valued quantity as ``5``
    and it is read back as an ``int``. ``bool`` is excluded because
    it is a subclass of ``int`` and would pass a naive isinstance check.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number, got {type(value).__name__}")


def require_finite(value: float, field_name: str) -> None:
    """Require a finite real number (rejecting ``nan`` and ``inf``)."""

    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")


def require_finite_float(value: object, field_name: str) -> float:
    """A finite real number as ``float``; ``bool`` and strings are refused.

    Accepts any :class:`numbers.Real`, so a ``numpy.float64`` or
    ``numpy.int32`` read from a measurement table passes as readily as a
    YAML ``int`` or ``float``. ``bool`` registers as an integer and is
    excluded explicitly; a string is refused rather than parsed, so a
    quoted number in a payload is reported as the writer mistake it is.
    """

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a finite real number, got {type(value).__name__}")
    number = float(value)
    require_finite(number, field_name)
    return number


def require_positive_float(value: object, field_name: str) -> float:
    """Require a finite positive real number and return it as ``float``.

    Rejects strings, bools, and non-finite values outright rather than
    coercing via ``float()``: a silent coercion would let
    ``require_positive_float("0.09", ...)`` pass and land a string-origin
    pixel size in a scientific record.
    """

    number = require_finite_float(value, field_name)
    if number <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value}")
    return number


def require_non_negative_float(value: object, field_name: str) -> float:
    """Require a finite real number that is zero or greater, as ``float``.

    For thresholds where zero means "no floor", such as a minimum mean
    intensity; strings and bools are refused as in :func:`require_finite_float`.
    """

    number = require_finite_float(value, field_name)
    if number < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return number


def require_sha256(value: object, field_name: str) -> str:
    """Validate a 64-character lowercase hex SHA256 digest and return it.

    Uppercase hex is rejected so that equality comparisons downstream
    (provenance joins, dict keys) need not normalise case. An all-zero digest
    is rejected as a placeholder rather than a real hash. A non-string value
    raises ``TypeError`` through :func:`require_text`.
    """

    text = require_text(value, field_name)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA256 string")
    if set(text) == {"0"}:
        raise ValueError(f"{field_name} must be a real SHA256 digest, not an all-zero placeholder")
    return text


def optional_sha256(value: object, field_name: str) -> str | None:
    """``None`` for an absent digest; otherwise a checked SHA-256 as in :func:`require_sha256`."""

    if value is None:
        return None
    return require_sha256(value, field_name)


def require_sha1(value: object, field_name: str) -> str:
    """Validate a 40-character lowercase hex SHA1 digest (a git object id).

    Same case discipline as :func:`require_sha256`: uppercase hex is rejected
    so downstream equality comparisons need not normalise case, and an
    all-zero digest is rejected as a placeholder rather than a real commit.
    """

    text = require_text(value, field_name)
    if len(text) != 40 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"{field_name} must be a 40-character lowercase hex SHA1 string")
    if set(text) == {"0"}:
        raise ValueError(f"{field_name} must be a real SHA1 digest, not an all-zero placeholder")
    return text


def require_non_negative_int(value: object, field_name: str) -> int:
    """Require a non-negative ``int``; ``bool`` and ``float`` are refused.

    Composes the strict-``int`` guard of :func:`require_int` (which excludes
    ``bool`` and integer-valued floats) and adds the sign constraint, for
    counts and sizes where a negative value is meaningless.
    """

    require_int(value, field_name)
    count = cast(int, value)
    if count < 0:
        raise ValueError(f"{field_name} must be non-negative, got {count}")
    return count


def require_positive_int(value: object, field_name: str) -> int:
    """Require an ``int`` greater than zero; ``bool`` and ``float`` are refused.

    For counts that must name at least one thing: a plane count, a tile
    size, a number of workers.
    """

    require_int(value, field_name)
    count = cast(int, value)
    if count <= 0:
        raise ValueError(f"{field_name} must be > 0, got {count}")
    return count


def optional_positive_int(value: object, field_name: str) -> int | None:
    """``None`` for an absent count; otherwise a checked count as in :func:`require_positive_int`."""

    if value is None:
        return None
    return require_positive_int(value, field_name)


def require_exact_keys(
    payload: object,
    required: AbstractSet[str],
    field_name: str,
    *,
    optional: AbstractSet[str] = frozenset(),
) -> Mapping[str, Any]:
    """Refuse a mapping whose key set is not exactly ``required`` plus ``optional``.

    Both directions are errors and both are named in the message: a missing
    required key means the payload cannot be read, and an unexpected key means
    the writer believed in a field this schema does not have, usually a typo
    or a version skew that would otherwise be silently dropped.
    """

    mapping = require_mapping(payload, field_name)
    keys = set(mapping)
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"{field_name} is missing required keys: {missing}")
    unexpected = sorted(keys - required - optional)
    if unexpected:
        raise ValueError(f"{field_name} contains unknown keys: {unexpected}")
    return mapping


def reject_unknown_fields(
    payload: Mapping[str, object],
    allowed: AbstractSet[str],
    context: str,
) -> None:
    """Refuse a payload carrying a key outside ``allowed``, naming the first one sorted."""

    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"{context} contains unknown field {sorted(unknown)[0]!r}")


def require_unique(values: Iterable[str], field_name: str) -> None:
    """Refuse a sequence of identifiers that repeats one, naming the first repeat."""

    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {field_name}: {value}")
        seen.add(value)


def relative_posix_path(value: object, field_name: str) -> str:
    """Return ``value`` as a relative forward-slash path that stays inside its root.

    Refuses backslashes, absolute paths, drive-letter prefixes, and empty,
    ``.`` or ``..`` segments, so a recorded path resolves to the same file
    under any root on any platform.
    """

    text = provenance_text(value, field_name)
    path = PurePosixPath(text)
    if (
        "\\" in text
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or (path.parts and len(path.parts[0]) >= 2 and path.parts[0][1] == ":")
    ):
        raise ValueError(f"{field_name} must be a relative POSIX path")
    return path.as_posix()


COHORT_METADATA_FIELDS: tuple[str, ...] = (
    "condition",
    "replicate",
    "position",
    "objective",
    "acquisition_date",
    "glucose_mM",
    "insulin_nM",
)
_TOP_LEVEL_METADATA_FIELDS: tuple[str, ...] = (
    "sample_id",
    "slide_id",
    "experiment_id",
    "annotator",
    "microscope",
    "protocol",
    "cell_line",
)
ALL_METADATA_FIELDS: tuple[str, ...] = _TOP_LEVEL_METADATA_FIELDS + COHORT_METADATA_FIELDS
READABLE_METADATA_SOURCES: frozenset[str] = frozenset(METADATA_SOURCE_VALUES)
"""Allowed provenance sources for metadata fields on SamplePackage.

A populated metadata field carries its source so a downstream batch-aware
analysis can decide whether to trust it. The meaning of each source, and
which sources must name the recipe that produced the value, are documented
on ``MetadataSource`` and ``METADATA_SOURCES_REQUIRING_RECIPE_ID`` in
``provenance``."""

ALLOWED_PIXEL_SIZE_SOURCES: frozenset[str] = frozenset(PIXEL_SIZE_SOURCE_VALUES)


def validate_pixel_size_cross_check_fields(
    primary_source: str,
    cross_checked_sources: tuple[str, ...] | list[str],
    drift_warning: float | None,
) -> None:
    """Validate the two additive cross-source fields on package payloads.

    Every entry in ``cross_checked_sources`` must be a recognized
    ``PixelSizeSource`` value, and the tuple cannot contain
    ``primary_source`` (a source agreeing with itself is not
    cross-check evidence). The drift-warning value, when populated,
    must be a positive finite float AND must accompany a non-empty
    ``cross_checked_sources`` tuple (a bare drift magnitude with no
    cross-check context is not a useful provenance record).

    A ``user_supplied`` primary source may carry cross-checked sources: a
    person who types a pixel size over the one the image's metadata states
    is shown both values and chooses, and the package then records the
    typed value, the metadata source it was compared with, and how far
    apart the two were.
    """

    if not isinstance(cross_checked_sources, (tuple, list)):
        raise TypeError(
            "pixel_size_um_cross_checked_sources must be a tuple or list, got "
            f"{type(cross_checked_sources).__name__}"
        )
    for source in cross_checked_sources:
        if source not in ALLOWED_PIXEL_SIZE_SOURCES:
            raise ValueError(
                "pixel_size_um_cross_checked_sources entries must be in "
                f"{sorted(ALLOWED_PIXEL_SIZE_SOURCES)}, got {source!r}"
            )
        if source == primary_source:
            raise ValueError(
                "pixel_size_um_cross_checked_sources cannot contain the "
                f"primary pixel_size_um_source ({primary_source!r}); a source "
                "agreeing with itself is not cross-check evidence"
            )
    seen_sources: set[str] = set()
    for source in cross_checked_sources:
        if source in seen_sources:
            raise ValueError(
                "pixel_size_um_cross_checked_sources contains the duplicate "
                f"entry {source!r}"
            )
        seen_sources.add(source)
    if drift_warning is None:
        return
    if isinstance(drift_warning, bool) or not isinstance(drift_warning, (int, float)):
        raise TypeError(
            "pixel_size_um_cross_check_drift_warning_absolute_um_per_px "
            f"must be float or None, got {type(drift_warning).__name__}"
        )
    drift_value = float(drift_warning)
    if not math.isfinite(drift_value) or drift_value <= 0.0:
        raise ValueError(
            "pixel_size_um_cross_check_drift_warning_absolute_um_per_px "
            f"must be a positive finite float, got {drift_warning!r}"
        )
    if not cross_checked_sources:
        raise ValueError(
            "pixel_size_um_cross_check_drift_warning_absolute_um_per_px is "
            "populated but pixel_size_um_cross_checked_sources is empty; "
            "the drift magnitude requires at least one cross-check source "
            "for context"
        )


# The cross-check fields of a pixel size, as sample.yaml names them; a run
# record of an image copies them from its package under the same names.
PIXEL_SIZE_CROSS_CHECK_KEYS: tuple[str, ...] = (
    "pixel_size_um_cross_checked_sources",
    "pixel_size_um_cross_checked_stated_um_per_px",
    "pixel_size_um_cross_check_drift_warning_absolute_um_per_px",
    "pixel_size_um_stated_by_channel",
)


def validated_pixel_size_cross_check_stated_values(
    cross_checked_sources: tuple[str, ...] | list[str],
    stated_um_per_px: object,
) -> dict[str, float]:
    """The pixel size each cross-checked source states, keyed by source, in source order.

    Every key must be one of ``cross_checked_sources``; a source may be
    absent, in which case the record names the source without its value.
    Values are positive finite µm/px.
    """

    if stated_um_per_px is None:
        return {}
    if not isinstance(stated_um_per_px, Mapping):
        raise TypeError(
            "pixel_size_um_cross_checked_stated_um_per_px must be a mapping of "
            f"source to µm/px, got {type(stated_um_per_px).__name__}"
        )
    values: dict[str, float] = {}
    for source, value in stated_um_per_px.items():
        if source not in cross_checked_sources:
            raise ValueError(
                "pixel_size_um_cross_checked_stated_um_per_px names "
                f"{source!r}, which is not among pixel_size_um_cross_checked_sources"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"pixel_size_um_cross_checked_stated_um_per_px[{source!r}] must be a "
                f"number, got {type(value).__name__}"
            )
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(
                f"pixel_size_um_cross_checked_stated_um_per_px[{source!r}] must be a "
                f"positive finite µm/px, got {value!r}"
            )
        values[str(source)] = float(value)
    return {source: values[source] for source in cross_checked_sources if source in values}


_FILE_PIXEL_SIZE_SOURCES: frozenset[str] = ALLOWED_PIXEL_SIZE_SOURCES - {
    "user_supplied",
    "user_supplied_folder",
}


def validated_pixel_size_stated_by_channel(stated_by_channel: object) -> dict[int, dict[str, float]]:
    """What each channel file of an image states about its pixel size, by channel position, in order.

    A mapping of channel position (a non-negative integer) to a mapping of
    file source to the positive finite µm/px it states, empty for a channel
    file that states none. A value typed by hand or entered for a folder is
    not anything a file states and is refused. It describes channel files
    that do not state one pixel size, so it names at least two channels.
    ``None`` and an empty mapping read as no record.
    """

    if stated_by_channel is None:
        return {}
    if not isinstance(stated_by_channel, Mapping):
        raise TypeError(
            "pixel_size_um_stated_by_channel must be a mapping of channel position to "
            f"what its file states, got {type(stated_by_channel).__name__}"
        )
    if not stated_by_channel:
        return {}
    if len(stated_by_channel) < 2:
        raise ValueError(
            "pixel_size_um_stated_by_channel names one channel; it records channel "
            "files that do not state one pixel size, so it names at least two"
        )
    record: dict[int, dict[str, float]] = {}
    for channel, stated in stated_by_channel.items():
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
            raise ValueError(
                "pixel_size_um_stated_by_channel keys must be channel positions "
                f"(non-negative integers), got {channel!r}"
            )
        if not isinstance(stated, Mapping):
            raise TypeError(
                f"pixel_size_um_stated_by_channel[{channel}] must be a mapping of source "
                f"to µm/px, got {type(stated).__name__}"
            )
        values: dict[str, float] = {}
        for source, value in stated.items():
            if source not in _FILE_PIXEL_SIZE_SOURCES:
                raise ValueError(
                    f"pixel_size_um_stated_by_channel[{channel}] names {source!r}, which "
                    f"is not a source a file states; expected one of "
                    f"{sorted(_FILE_PIXEL_SIZE_SOURCES)}"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"pixel_size_um_stated_by_channel[{channel}][{source!r}] must be a "
                    f"number, got {type(value).__name__}"
                )
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(
                    f"pixel_size_um_stated_by_channel[{channel}][{source!r}] must be a "
                    f"positive finite µm/px, got {value!r}"
                )
            values[str(source)] = float(value)
        record[int(channel)] = values
    return {channel: record[channel] for channel in sorted(record)}


def pixel_size_stated_by_channel_fingerprint_form(
    stated_by_channel: Mapping[int, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """What each channel file states, keyed by the channel position written as text.

    The form a fingerprint hashes: a fingerprint encodes mappings keyed by
    text only, and the record is keyed by channel position. Every key of the
    record is an integer, so the text of each is unambiguous within it.
    """

    return {
        str(int(channel)): {str(source): float(value) for source, value in stated.items()}
        for channel, stated in validated_pixel_size_stated_by_channel(stated_by_channel).items()
    }


def validated_sample_payload_path(value: str | Path) -> Path:
    """Return ``value`` as a payload path inside the package directory, or refuse it."""
    path = Path(value)
    # Path.is_absolute() is platform-dependent: on Windows a leading-slash
    # POSIX path such as "/absolute.zarr" reports as relative because it
    # carries no drive letter, so a package authored on one platform could
    # smuggle an absolute payload path past a validator running on another.
    # Reject anything that is rooted or drive-qualified under either path
    # flavour.
    text = str(value).replace("\\", "/")
    posix = PurePosixPath(text)
    if path.is_absolute() or posix.is_absolute() or PureWindowsPath(text).drive:
        raise ValueError("payload_path must be relative to the sample package directory")
    if path == Path("."):
        raise ValueError("payload_path must name a payload directory")
    if any(part == ".." for part in posix.parts):
        raise ValueError("payload_path must not contain parent-directory traversal")
    return path


_ALLOWED_ANNOTATION_LAYER_STATUSES = {
    "complete",
    "incomplete",
    "not_applicable",
}


def optional_text(value: object, field_name: str) -> str | None:
    """``None`` or blank means absent; otherwise the stripped ``str``.

    Never coerces: a non-string value is a ``TypeError``, not something to
    stringify. A value that is only whitespace is absence, not the empty
    string, so a YAML field written as ``cell_line: ""`` round-trips to the
    unset state rather than to a field that claims to carry a value.

    Carries no provenance claim. A field whose value asserts where a datum
    came from routes through :func:`optional_provenance_text` instead, which
    adds the placeholder rejection.
    """

    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str or None, got {type(value).__name__}")
    return value.strip() or None


def present_text_or_none(value: object, field_name: str) -> str | None:
    """Absent when the value is ``None``; text that is present must be real.

    The fail-closed sibling of :func:`optional_text`: a blank string is
    refused rather than read as absence. Use it for an identity a reader
    never writes blank and that takes part in grouping, such as a replicate
    or well id in a sidecar, where a blank read as "not set" would split
    one unit into two rather than stop the run.
    """

    if value is None:
        return None
    return require_text(value, field_name)


def provenance_text(value: object, field_name: str) -> str:
    """A required provenance field: non-empty text that is not a placeholder.

    Raises :class:`~ciliascope.errors.InputRefusal` for placeholder content, so
    the refusal sentence can be shown to the user verbatim. ``InputRefusal``
    subclasses ``ValueError``, so callers catching ``ValueError`` still catch
    it.
    """

    text = require_text(value, field_name).strip()
    _reject_placeholder_provenance_text(text, field_name)
    return text


def optional_provenance_text(value: object, field_name: str) -> str | None:
    """An optional provenance field: absent, or text that is not a placeholder."""

    text = optional_text(value, field_name)
    if text is not None:
        _reject_placeholder_provenance_text(text, field_name)
    return text


def require_member(value: object, field_name: str, allowed: set[str]) -> str:
    text = require_text(value, field_name)
    if text not in allowed:
        raise ValueError(f"{field_name} must be one of {sorted(allowed)}, got {text!r}")
    return text


def _reject_placeholder_provenance_text(text: str, field_name: str) -> None:
    if is_placeholder_provenance_text(text):
        raise InputRefusal(
            f"{field_name} must be absent when unknown, not placeholder {text!r}"
        )


def require_iso_timestamp(value: str, field_name: str) -> None:
    """Refuse a value that is not an ISO-8601 timestamp (``Z`` suffix allowed)."""

    from datetime import datetime

    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO timestamp, got {value!r}") from exc


def require_utc_timestamp(value: str, field_name: str) -> None:
    """Refuse a value that is not an ISO-8601 timestamp at UTC offset zero.

    Both the ``Z`` and ``+00:00`` spellings are accepted; a naive timestamp or
    one at any other offset is refused, because records compared across
    machines must agree on when something happened.
    """

    from datetime import datetime, timedelta

    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value

    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must be an ISO-8601 UTC timestamp")


_GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")


def require_git_sha(value: object, field_name: str) -> str:
    """Return ``value`` when it is a real 40-character lowercase git commit SHA.

    One character repeated forty times (all zeros, all ``a``) is the shape a
    placeholder takes where no commit was known, so it is refused: provenance
    must not name a commit that never existed.
    """

    text = require_text(value, field_name)
    if _GIT_SHA_RE.fullmatch(text) is None:
        raise ValueError(f"{field_name} must be a 40-character lowercase git SHA")
    if len(set(text)) == 1:
        raise ValueError(f"{field_name} must not be a placeholder git SHA")
    return text


def require_iso_date(value: str, field_name: str) -> None:
    """Reject anything that is not a calendar date in ISO-8601 ``YYYY-MM-DD``.

    The schema treats ``acquisition_date`` as an ordering key for
    temporal analysis; freeform strings like ``"yesterday"`` or
    ``"2026/04/15"`` would silently misorder samples on lexicographic
    sort. :func:`~ciliascope.contracts.provenance.is_iso_calendar_date` is
    the predicate; this wrapper raises a ``ValueError`` naming the field
    when it rejects.
    """
    if not is_iso_calendar_date(value):
        raise ValueError(
            f"{field_name} must be ISO-8601 calendar date YYYY-MM-DD, got {value!r}"
        )


def require_nonnegative_finite_coordinate(value: object, field_name: str) -> None:
    require_real_number(value, field_name)
    require_finite(float(value), field_name)
    if float(value) < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def require_annotation_layer_status(
    value: object,
    field_name: str,
) -> AnnotationLayerStatus:
    status = require_text(value, field_name)
    if status not in _ALLOWED_ANNOTATION_LAYER_STATUSES:
        raise ValueError(
            f"{field_name} must be one of "
            f"{sorted(_ALLOWED_ANNOTATION_LAYER_STATUSES)}, got {status!r}"
        )
    return cast(AnnotationLayerStatus, status)


def normalize_extra(value: object) -> dict[str, str]:
    """Stripped text of the ``extra`` mapping; blank entries dropped, placeholder values refused."""
    if value is None or value == {}:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"extra must be a mapping of string keys to string values, got {type(value).__name__}"
        )
    normalized: dict[str, str] = {}
    for key, raw in value.items():
        key_text = str(key).strip()
        if not key_text:
            continue
        if raw is None:
            continue
        value_text = str(raw).strip()
        if not value_text:
            continue
        _reject_placeholder_provenance_text(value_text, f"extra[{key_text!r}]")
        normalized[key_text] = value_text
    return normalized


NUMERIC_COHORT_FIELDS: frozenset[str] = frozenset({"glucose_mM", "insulin_nM"})

# Metadata fields a folder-name (or filename) recipe may fill, and therefore
# the only fields the ``metadata_sources`` provenance block may attest. This is the
# editable cohort metadata plus the three editable sample-metadata fields the
# loader form exposes. Identity (sample_id, slide_id, experiment_id) and
# annotator are deliberately excluded: identity comes from sample-identity
# parsing and the annotator from the plugin setting, never from a folder-name
# recipe. The knowledge layer enforces the same boundary on recipe targets via
# ``COHORT_PATTERN_TARGET_FIELDS``; a contract test pins the two sets equal.
RECIPE_ATTRIBUTABLE_METADATA_FIELDS: frozenset[str] = frozenset(
    COHORT_METADATA_FIELDS
) | frozenset({"microscope", "protocol", "cell_line"})

# Fields whose source the ``metadata_sources`` block records whatever that
# source is, not only when a recipe produced the value. The instrument is the
# grouping key of a leave-one-microscope-out split, so a reader must be able
# to tell a model name the acquisition software recorded (``leica_sidecar``,
# ``ome_xml``) from one typed by hand or guessed from a folder name.
SOURCE_ALWAYS_RECORDED_METADATA_FIELDS: frozenset[str] = frozenset(
    {"microscope", "objective"}
)


def validate_metadata_sources_block(payload: Mapping[str, object]) -> None:
    """Reject an ill-formed ``metadata_sources`` provenance block before construction.

    The block records the provenance of recipe-derived metadata values and
    of the instrument fields (see :func:`_metadata_source_kwargs_for_field`).
    It may only name recipe-attributable fields, and only fields that
    actually carry a value in the same manifest. An entry attributing a value that was never
    written, or attributing recipe origin to an identity field that a recipe
    can never produce, claims traceability the package cannot honour.
    """

    raw = payload.get("metadata_sources")
    if raw is None:
        return
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"metadata_sources must be a mapping, got {type(raw).__name__}"
        )
    for field_name, entry in raw.items():
        if field_name not in RECIPE_ATTRIBUTABLE_METADATA_FIELDS:
            raise ValueError(
                f"metadata_sources names field {field_name!r}, which is not a "
                "recipe-attributable metadata field; valid fields are "
                f"{sorted(RECIPE_ATTRIBUTABLE_METADATA_FIELDS)}"
            )
        if payload.get(field_name) is None:
            raise ValueError(
                f"metadata_sources[{field_name!r}] attests provenance but "
                f"{field_name} carries no value in this manifest"
            )
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"metadata_sources[{field_name!r}] must be a mapping carrying "
                "a 'source'"
            )
        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"metadata_sources[{field_name!r}] must carry a non-empty "
                "'source'"
            )


def _metadata_source_kwargs_for_field(
    payload: Mapping[str, object],
    field_name: str,
) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    source_key = f"{field_name}_source"
    recipe_key = f"{field_name}_source_recipe_id"
    raw_value = payload.get(field_name)
    # The nested ``metadata_sources`` block is authoritative for the fields
    # it names (recipe-derived values and the instrument fields); it is the
    # only per-field provenance a manifest is written with. A field it does
    # not name is read from the flat ``<field>_source`` and
    # ``<field>_source_recipe_id`` keys; a value with no source key reads as
    # ``legacy_unattested``, a value whose source nothing recorded.
    sources_block = payload.get("metadata_sources")
    entry = (
        sources_block.get(field_name)
        if isinstance(sources_block, Mapping)
        else None
    )
    if isinstance(entry, Mapping):
        raw_source = entry.get("source")
        kwargs[source_key] = None if raw_source is None else str(raw_source)
        raw_recipe = entry.get("recipe_id")
        if raw_recipe is not None:
            kwargs[recipe_key] = str(raw_recipe)
        return kwargs
    if source_key in payload:
        raw_source = payload.get(source_key)
        kwargs[source_key] = None if raw_source is None else str(raw_source)
    elif raw_value is not None:
        kwargs[source_key] = "legacy_unattested"
    elif field_name in payload:
        kwargs[source_key] = None
    if recipe_key in payload:
        raw_recipe_id = payload.get(recipe_key)
        kwargs[recipe_key] = None if raw_recipe_id is None else str(raw_recipe_id)
    return kwargs


def extract_top_level_metadata_source_kwargs(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Read the ``*_source`` and ``*_source_recipe_id`` values of the top-level metadata fields."""
    kwargs: dict[str, object] = {}
    for field_name in _TOP_LEVEL_METADATA_FIELDS:
        kwargs.update(_metadata_source_kwargs_for_field(payload, field_name))
    return kwargs


def extract_cohort_metadata_kwargs(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Read cohort-metadata fields and their *_source enums from a manifest.

    Numeric fields (glucose_mM, insulin_nM) are coerced through ``float``
    so a YAML integer round-trips to the documented float type.
    """
    kwargs: dict[str, object] = {}
    for field_name in COHORT_METADATA_FIELDS:
        if field_name in payload:
            raw_value = payload[field_name]
            if raw_value is not None:
                if field_name in NUMERIC_COHORT_FIELDS:
                    kwargs[field_name] = float(cast(float | int | str, raw_value))
                else:
                    kwargs[field_name] = str(raw_value)
        kwargs.update(_metadata_source_kwargs_for_field(payload, field_name))
    return kwargs
