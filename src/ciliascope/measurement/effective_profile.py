"""Resolve and materialize the effective measurement profile beside a run's tables.

Writes ``measurement_profile.yaml`` (the exact settings measured) and
``measurement_profile_origin.yaml`` (source path, written-copy SHA-256, and whether a
requested confluence floor went unapplied) for cross-run reproducibility.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml
from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.measurement.profile_reading import (
    MeasurementProfileUnusable,
    profile_label,
    read_measurement_profile,
)
from ciliascope.measurement.signal_roles import with_signal_role_bindings

STATED_PROFILE_NAME = "measurement_profile.yaml"
PROFILE_ORIGIN_NAME = "measurement_profile_origin.yaml"
"""Beside a written effective profile: the profile file it was written from.

Holds ``profile_path``, the absolute path of that file, and
``written_profile_sha256``, the digest of the copy as written. The digest ties
the record to those bytes, so a copy replaced by hand is not attributed to a
file it did not come from. ``confluence_floor_not_applied: true`` is present
when the run or the profile asked confluence to count only nuclei meeting the
minimum diameter and no minimum was stated: the copy then records
``all_nucleus_foreground``, what was measured, and this key records what was
asked.
"""


CONFLUENCE_FLOOR_NOT_APPLIED = (
    "Confluence was asked to leave out nuclei below the minimum nucleus "
    "diameter, but no minimum was stated, so it counts every nucleus pixel."
)


def effective_measurement_profile(
    stated: MeasurementProfile,
    *,
    minimum_nucleus_diameter_um: float | None,
    channels: SampleChannels | None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
    signal_markers: tuple[str, ...] | None = None,
) -> MeasurementProfile:
    """Apply run thresholds (µm), edge exclusions, confluence policy and signal-marker
    bindings before fingerprinting. Without a nucleus diameter floor, record all
    nucleus foreground for confluence.
    """

    effective = stated
    if minimum_nucleus_diameter_um is not None:
        effective = effective.stating_minimum_nucleus_diameter_um(minimum_nucleus_diameter_um)
    if confluence_area is not None:
        effective = effective.stating_confluence_area(confluence_area)
    if excluded_edges:
        effective = effective.stating_excluded_edges(excluded_edges)
    if minimum_cilium_length_um is not None:
        effective = effective.stating_minimum_cilium_length_um(minimum_cilium_length_um)
    aggregator = effective.field_aggregator
    if (
        aggregator.confluence_area == "nuclei_meeting_minimum_diameter"
        and aggregator.minimum_nucleus_diameter_um is None
    ):
        effective = replace(
            effective,
            field_aggregator=replace(aggregator, confluence_area="all_nucleus_foreground"),
        )
    return with_signal_role_bindings(
        effective,
        channels,
        marker_library=marker_library,
        named_channel_index=named_channel_index,
        signal_markers=signal_markers,
    )


def confluence_floor_not_applied_notice(
    stated: MeasurementProfile,
    *,
    minimum_nucleus_diameter_um: float | None,
    confluence_area: str | None,
) -> str | None:
    """A sentence when confluence was asked to drop small nuclei and could not.

    ``None`` unless the run or the profile asks confluence to count only
    nuclei meeting the minimum diameter while neither states a minimum.
    """

    requested = (
        stated.field_aggregator.confluence_area if confluence_area is None else confluence_area
    )
    if requested != "nuclei_meeting_minimum_diameter":
        return None
    if (
        minimum_nucleus_diameter_um is not None
        or stated.field_aggregator.minimum_nucleus_diameter_um is not None
    ):
        return None
    return CONFLUENCE_FLOOR_NOT_APPLIED


def stated_profile_for_run(
    profile_path: str | Path,
    *,
    minimum_nucleus_diameter_um: float | None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
) -> MeasurementProfile:
    """Read ``profile_path`` and verify run-level settings do not conflict with it.

    Raises ``MeasurementProfileUnusable`` if the file is unreadable/invalid or if the
    run contradicts a minimum nucleus diameter, non-default confluence area,
    non-empty excluded edges, or positive minimum cilium length already stated in the
    profile.
    """

    stated = read_measurement_profile(profile_path)
    refuse_a_second_minimum(
        stated, profile_path, minimum_nucleus_diameter_um=minimum_nucleus_diameter_um
    )
    refuse_a_conflicting_confluence_area(stated, profile_path, confluence_area=confluence_area)
    refuse_conflicting_excluded_edges(stated, profile_path, excluded_edges=excluded_edges)
    refuse_a_conflicting_minimum_cilium_length(
        stated, profile_path, minimum_cilium_length_um=minimum_cilium_length_um
    )
    return stated


def refuse_a_second_minimum(
    stated: MeasurementProfile,
    profile_path: str | Path,
    *,
    minimum_nucleus_diameter_um: float | None,
) -> None:
    """Refuse a nucleus floor given to a run whose profile already states one.

    Raises :class:`MeasurementProfileUnusable` naming the profile at
    ``profile_path`` and both values.
    """

    already = stated.field_aggregator.minimum_nucleus_diameter_um
    if minimum_nucleus_diameter_um is not None and already is not None:
        raise MeasurementProfileUnusable(
            profile_label(profile_path),
            f"it already states a minimum nucleus diameter of {already:g} µm and this "
            f"run was given {float(minimum_nucleus_diameter_um):g} µm; change the value "
            "in the profile, so the measurement names the minimum it used",
        )


def refuse_a_conflicting_confluence_area(
    stated: MeasurementProfile,
    profile_path: str | Path,
    *,
    confluence_area: str | None,
) -> None:
    """Refuse a confluence area that contradicts the one the profile states.

    A profile at the default ``all_nucleus_foreground`` accepts either mode
    from the run. Raises :class:`MeasurementProfileUnusable` naming the
    profile at ``profile_path`` and both modes.
    """

    already = stated.field_aggregator.confluence_area
    if (
        confluence_area is not None
        and already != "all_nucleus_foreground"
        and confluence_area != already
    ):
        raise MeasurementProfileUnusable(
            profile_label(profile_path),
            f"it states the confluence area {already} and this run was given "
            f"{confluence_area}; change the value in the profile, so the "
            "measurement names the confluence it reports",
        )


def refuse_conflicting_excluded_edges(
    stated: MeasurementProfile,
    profile_path: str | Path,
    *,
    excluded_edges: tuple[str, ...] | None,
) -> None:
    """Refuse an edge set that contradicts the one the profile states.

    A profile that excludes no edge accepts any set from the run, and a run
    that states none (``None`` or empty) keeps the profile's. Raises
    :class:`MeasurementProfileUnusable` naming the profile at ``profile_path``
    and both sets.
    """

    already = tuple(stated.field_aggregator.excluded_edges)
    if excluded_edges and already and set(excluded_edges) != set(already):
        raise MeasurementProfileUnusable(
            profile_label(profile_path),
            f"it excludes the image edges {', '.join(already)} and this run was given "
            f"{', '.join(excluded_edges)}; change the value in the profile, so the "
            "measurement names the edges it left out",
        )


def refuse_a_conflicting_minimum_cilium_length(
    stated: MeasurementProfile,
    profile_path: str | Path,
    *,
    minimum_cilium_length_um: float | None,
) -> None:
    """Refuse a minimum cilium length that contradicts the one the profile states.

    A profile stating none (zero) accepts any minimum from the run, and a run
    stating none (``None`` or zero) keeps the profile's. Raises
    :class:`MeasurementProfileUnusable` naming the profile at
    ``profile_path`` and both values.
    """

    already = stated.field_aggregator.minimum_cilium_length_um
    if (
        minimum_cilium_length_um is not None
        and float(minimum_cilium_length_um) > 0.0
        and already > 0.0
        and float(minimum_cilium_length_um) != already
    ):
        raise MeasurementProfileUnusable(
            profile_label(profile_path),
            f"it states a minimum cilium length of {already:g} µm and this run was "
            f"given {float(minimum_cilium_length_um):g} µm; change the value in the "
            "profile, so the measurement names the minimum it used",
        )


def materialize_effective_profile(
    output_dir: str | Path,
    profile_path: str | Path,
    *,
    minimum_nucleus_diameter_um: float | None,
    channels: SampleChannels | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
    signal_markers: tuple[str, ...] | None = None,
) -> Path:
    """Write ``measurement_profile.yaml`` and ``measurement_profile_origin.yaml`` into
    ``output_dir``.

    Creates ``output_dir`` if absent, chains origin tracking when ``profile_path`` is
    itself a materialized copy, records the written file's SHA-256, and flags
    ``confluence_floor_not_applied`` when applicable. Raises
    ``MeasurementProfileUnusable``, ``ValueError``, or ``TypeError`` on invalid
    settings.
    """

    stated = stated_profile_for_run(
        profile_path,
        minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
        confluence_area=confluence_area,
        excluded_edges=excluded_edges,
        minimum_cilium_length_um=minimum_cilium_length_um,
    )
    effective = effective_measurement_profile(
        stated,
        minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
        channels=channels,
        confluence_area=confluence_area,
        excluded_edges=excluded_edges,
        minimum_cilium_length_um=minimum_cilium_length_um,
        marker_library=marker_library,
        named_channel_index=named_channel_index,
        signal_markers=signal_markers,
    )
    floor_not_applied = (
        confluence_floor_not_applied_notice(
            stated,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            confluence_area=confluence_area,
        )
        is not None
    )
    # Resolved before the copy is written: when the profile given is itself a
    # written copy (this directory's own, or another run's), the new copy
    # traces to the same file that one did.
    origin = profile_origin_path(profile_path).resolve()
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / STATED_PROFILE_NAME
    write_yaml(target, effective.to_dict())
    origin_record: dict[str, object] = {
        "profile_path": origin.as_posix(),
        "written_profile_sha256": sha256_of_file(target),
    }
    if floor_not_applied:
        origin_record["confluence_floor_not_applied"] = True
    write_yaml(output_root / PROFILE_ORIGIN_NAME, origin_record)
    return target


def confluence_floor_was_not_applied(written_profile: str | Path) -> bool:
    """Whether the copy at ``written_profile`` was asked for a floor it could not apply.

    Read from the record :func:`materialize_effective_profile` writes beside
    the copy; a copy with no such record answers False.
    """

    record = read_yaml_mapping_or_none(Path(written_profile).with_name(PROFILE_ORIGIN_NAME))
    return record is not None and record.get("confluence_floor_not_applied") is True


def profile_origin_path(profile_path: str | Path) -> Path:
    """The source file for a measurement profile.

    For a copy written by :func:`materialize_effective_profile` this is the
    file the copy was written from, as long as that file still exists and the
    copy is unchanged since it was written. Any other profile, and a copy
    whose origin can no longer be established, is its own origin.
    """

    path = Path(profile_path)
    if path.name != STATED_PROFILE_NAME:
        return path
    record = read_yaml_mapping_or_none(path.with_name(PROFILE_ORIGIN_NAME))
    if record is None:
        return path
    origin = record.get("profile_path")
    if not isinstance(origin, str) or not Path(origin).is_file():
        return path
    if not path.is_file() or record.get("written_profile_sha256") != sha256_of_file(path):
        return path
    return Path(origin)
