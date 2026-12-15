"""Reduce long-form intensity profiles to per-well and per-condition mean profiles.

A profile is functional data: the display is one mean curve per well on a
common fractional-arclength grid, and one mean across wells per condition
with a t-based band across those wells. No pointwise test is run; a claim
about a profile reduces first to a predeclared scalar (the tip-to-base
ratio), which the scalar families carry.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from ciliascope.contracts.measurement_output import BASE_DESIGNATION_SOURCE_COLUMN
from ciliascope.contracts.measurement_profile import (
    FALLBACK_BASE_DESIGNATION_SOURCE,
    row_is_excluded,
)

if TYPE_CHECKING:
    from .run_folder import RunFolder

GRID_POINTS = 50
"""Fractional arclength grid, base (0) to tip (1), inclusive."""

MIN_SAMPLES_PER_CILIUM = 5
"""A cilium with fewer profile samples cannot be interpolated onto the grid."""

INTENSITY_MEASUREMENT_ID = "intensity_au"
"""The ``measurement_id`` of an intensity sample in ``per_cilium_profiles.csv``."""

PROFILE_TABLE_ROLE = "per_cilium_profiles"
PER_CILIUM_TABLE_ROLE = "per_cilium"

GRID = np.linspace(0.0, 1.0, GRID_POINTS)


@dataclass(frozen=True)
class WellProfile:
    """One well's mean intensity curve on :data:`GRID`.

    Attributes
    ----------
    group, replicate : str
        The well's condition and replicate label.
    mean : np.ndarray
        The mean of the well's cilium curves, one value per grid point.
    cilium_count : int
        Cilia behind the mean.
    image_count : int
        Images that contributed those cilia.

    ``counted`` and ``assumed`` are described where they are declared.
    """

    group: str
    replicate: str
    mean: np.ndarray
    cilium_count: int
    image_count: int
    counted: bool = True
    """The well enters its condition's mean and band; an uncounted well is drawn alone."""
    assumed: bool = False
    """The well is its group's assumed replicate, not a declared one."""


@dataclass(frozen=True)
class ConditionProfile:
    """One condition's mean curve across its counted wells.

    Attributes
    ----------
    group : str
        The condition.
    mean : np.ndarray
        The mean of the counted wells' curves, one value per grid point.
    ci_low, ci_high : np.ndarray or None
        The t-interval bounds across wells; ``None`` with one well.
    well_count : int
        Counted wells.
    cilium_count : int
        Cilia behind those wells.
    """

    group: str
    mean: np.ndarray
    ci_low: np.ndarray | None
    ci_high: np.ndarray | None
    well_count: int
    cilium_count: int


@dataclass(frozen=True)
class MarkerProfileReduction:
    """One marker's intensity profiles reduced per well and per condition.

    Attributes
    ----------
    marker_id : str
        The marker whose intensity samples were read.
    grid : np.ndarray
        A copy of :data:`GRID`.
    wells : Mapping[tuple of str, WellProfile]
        Every well with at least one drawn cilium, keyed
        ``(group, replicate)``, counted or not.
    conditions : Mapping[str, ConditionProfile]
        Each condition with at least one counted well.
    excluded_short_cilia : int
        Cilia with fewer than :data:`MIN_SAMPLES_PER_CILIUM` samples.

    The other fields are described where they are declared.
    """

    marker_id: str
    grid: np.ndarray
    wells: Mapping[tuple[str, str], WellProfile]
    conditions: Mapping[str, ConditionProfile]
    excluded_short_cilia: int
    excluded_unoriented_cilia: int = 0
    """Cilia whose base was fixed by the tie-break rather than the specimen.

    Their profile has no biological direction, so drawing it base to tip
    would be a coin flip; they are left out and counted."""
    excluded_malformed_cilia: int = 0
    """Cilia whose samples carry a non-finite value or span no arclength."""
    excluded_by_measurement_cilia: int = 0
    """Cilia the measurement left out of every statistic (their row names why
    in ``excluded_by``, such as an excluded image edge the cilium touches)."""
    excluded_by_measurement_by_group: Mapping[str, int] = field(default_factory=dict)
    """The same cilia by condition, over the wells the condition's mean counts."""


BIN_SPAN_MEASUREMENT_ID = "bin_span_um"
"""The ``measurement_id`` every base-to-tip bin writes, its span along the centerline."""


def read_profile_table_markers(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Read markers with intensity samples or bins from a profile table.

    Parameters
    ----------
    path : Path
        UTF-8 profile CSV file.

    Returns
    -------
    tuple[frozenset[str], frozenset[str]]
        Distinct marker identifiers for intensity samples and bin spans,
        respectively. Rows without a marker are skipped.
    """

    sampled: set[str] = set()
    binned: set[str] = set()
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            marker = row.get("marker_id")
            if not marker:
                continue
            measurement = row.get("measurement_id")
            if measurement == INTENSITY_MEASUREMENT_ID:
                sampled.add(marker)
            elif measurement == BIN_SPAN_MEASUREMENT_ID:
                binned.add(marker)
    return frozenset(sampled), frozenset(binned)


def read_profile_marker_ids(path: Path) -> frozenset[str]:
    """Read the markers with intensity samples.

    Parameters
    ----------
    path : Path
        UTF-8 profile CSV file.

    Returns
    -------
    frozenset[str]
        Distinct marker identifiers from :func:`read_profile_table_markers`.
    """

    return read_profile_table_markers(path)[0]


TableReader = Callable[[Path], Sequence[Mapping[str, str]]]
"""Returns the rows of one measurement table as the CSV reader would."""


def _read_rows(path: Path) -> tuple[dict[str, str], ...]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return tuple(csv.DictReader(handle))


def _read_profiles(
    rows: Sequence[Mapping[str, str]], path: Path, marker_id: str
) -> dict[str, list[tuple[float, float]]]:
    by_cilium: dict[str, list[tuple[float, float]]] = {}
    for number, row in enumerate(rows, start=2):
        if row.get("marker_id") != marker_id:
            continue
        if row.get("measurement_id") != INTENSITY_MEASUREMENT_ID:
            continue
        try:
            cilium_id = str(row["cilium_id"])
            sample = (float(row["arclength_um"]), float(row["value"]))
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(
                f"{path}:{number}: profile row lacks a cilium id or is not numeric ({err})"
            ) from err
        by_cilium.setdefault(cilium_id, []).append(sample)
    return by_cilium


def _oriented_cilium_ids(rows: Sequence[Mapping[str, str]]) -> frozenset[str]:
    """Cilia whose base the specimen fixed (nucleus proximity or basal body).

    A base fixed by the deterministic tie-break carries no biological
    direction; a table with no base-designation column cannot vouch for any.
    """

    oriented: set[str] = set()
    for row in rows:
        if BASE_DESIGNATION_SOURCE_COLUMN not in row or "cilium_id" not in row:
            return frozenset()
        source = (row.get(BASE_DESIGNATION_SOURCE_COLUMN) or "").strip()
        if source and source != FALLBACK_BASE_DESIGNATION_SOURCE:
            oriented.add(str(row["cilium_id"]))
    return frozenset(oriented)


SHORT = "short"
MALFORMED = "malformed"


def _on_grid(samples: Sequence[tuple[float, float]]) -> np.ndarray | str:
    """Interpolate one cilium's samples onto the fractional grid, or say why not.

    Arclength is normalised by the span of the sampled positions, so the first
    sample sits at 0 and the last at 1 whatever the cilium's length. A cilium
    with too few samples is ``SHORT``; one with a non-finite sample or no
    arclength span is ``MALFORMED``.
    """

    ordered = sorted(samples)
    if len(ordered) < MIN_SAMPLES_PER_CILIUM:
        return SHORT
    arclength = np.array([position for position, _ in ordered], dtype=np.float64)
    values = np.array([value for _, value in ordered], dtype=np.float64)
    if not np.all(np.isfinite(arclength)) or not np.all(np.isfinite(values)):
        return MALFORMED
    total = arclength[-1] - arclength[0]
    if total <= 0.0:
        return MALFORMED
    fraction = (arclength - arclength[0]) / total
    return np.interp(GRID, fraction, values)


def _group_rank(group: str, group_order: Sequence[str]) -> int:
    """Where a group falls in ``group_order``; groups it does not name come after."""

    return group_order.index(group) if group in group_order else len(group_order)


def reduce_marker_profiles(
    runs: Sequence[RunFolder],
    assignment: Mapping[tuple[str, str], tuple[str, str]],
    *,
    marker_id: str,
    confidence: float = 0.95,
    rows_for: TableReader | None = None,
    uncounted_wells: frozenset[tuple[str, str]] = frozenset(),
    assumed_wells: frozenset[tuple[str, str]] = frozenset(),
    group_order: Sequence[str] = (),
) -> MarkerProfileReduction:
    """Interpolate each eligible profile from base (0) to tip (1) over its own arclength
    span. Average cilia equally within wells and counted wells equally within
    conditions. Pointwise t intervals need two wells.

    Count omissions for excluded, unoriented, undersampled or invalid profiles.
    Without the per-cilium table every profile is unoriented.
    """

    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    per_well: dict[tuple[str, str], list[np.ndarray]] = {}
    images_per_well: dict[tuple[str, str], set[str]] = {}
    excluded = 0
    unoriented = 0
    malformed = 0
    left_out = 0
    left_out_by_group: dict[str, int] = {}
    read = _read_rows if rows_for is None else rows_for
    for run in runs:
        for image in run.images:
            key = assignment.get((run.run_id, image.sample_id))
            path = image.artifact_paths.get(PROFILE_TABLE_ROLE)
            if key is None or path is None:
                continue
            per_cilium = image.artifact_paths.get(PER_CILIUM_TABLE_ROLE)
            cilium_rows = (
                read(per_cilium)
                if per_cilium is not None and Path(per_cilium).is_file()
                else ()
            )
            oriented = _oriented_cilium_ids(cilium_rows) if cilium_rows else frozenset()
            excluded_ids = frozenset(
                str(row.get("cilium_id")) for row in cilium_rows if row_is_excluded(row)
            )
            for cilium_id, samples in _read_profiles(read(path), path, marker_id).items():
                if cilium_id in excluded_ids:
                    left_out += 1
                    if key not in uncounted_wells:
                        left_out_by_group[key[0]] = left_out_by_group.get(key[0], 0) + 1
                    continue
                if cilium_id not in oriented:
                    unoriented += 1
                    continue
                curve = _on_grid(samples)
                if isinstance(curve, str):
                    if curve == SHORT:
                        excluded += 1
                    else:
                        malformed += 1
                    continue
                per_well.setdefault(key, []).append(curve)
                images_per_well.setdefault(key, set()).add((run.run_id, image.sample_id))

    wells = {
        key: WellProfile(
            key[0],
            key[1],
            np.mean(curves, axis=0),
            len(curves),
            len(images_per_well[key]),
            key not in uncounted_wells,
            key in assumed_wells,
        )
        for key, curves in sorted(
            per_well.items(), key=lambda item: _group_rank(item[0][0], group_order)
        )
    }
    by_group: dict[str, list[WellProfile]] = {}
    for well in wells.values():
        if well.counted:
            by_group.setdefault(well.group, []).append(well)
    conditions: dict[str, ConditionProfile] = {}
    ordered = (
        *(group for group in group_order if group in by_group),
        *(group for group in by_group if group not in group_order),
    )
    for group in ordered:
        members = by_group[group]
        stack = np.stack([well.mean for well in members])
        mean = stack.mean(axis=0)
        count = len(members)
        if count >= 2:
            sd = stack.std(axis=0, ddof=1)
            half = float(stats.t.ppf(0.5 + confidence / 2.0, df=count - 1)) * sd / math.sqrt(count)
            low, high = mean - half, mean + half
        else:
            low = high = None
        conditions[group] = ConditionProfile(
            group, mean, low, high, count, sum(well.cilium_count for well in members)
        )
    return MarkerProfileReduction(
        marker_id,
        GRID.copy(),
        wells,
        conditions,
        excluded,
        unoriented,
        malformed,
        left_out,
        dict(
            sorted(
                left_out_by_group.items(),
                key=lambda item: (_group_rank(item[0], group_order), item[0]),
            )
        ),
    )


__all__ = [
    "BIN_SPAN_MEASUREMENT_ID",
    "GRID_POINTS",
    "INTENSITY_MEASUREMENT_ID",
    "MIN_SAMPLES_PER_CILIUM",
    "PER_CILIUM_TABLE_ROLE",
    "PROFILE_TABLE_ROLE",
    "ConditionProfile",
    "MarkerProfileReduction",
    "WellProfile",
    "read_profile_marker_ids",
    "read_profile_table_markers",
    "reduce_marker_profiles",
]
