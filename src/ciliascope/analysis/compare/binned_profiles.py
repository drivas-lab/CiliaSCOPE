"""Reduce each cilium's base-to-tip bins to per-well and per-condition profiles.

Measurement bins every measured channel's grown region along the cilium's
oriented centerline, from the base, in bins of one width ``bin_um``: bin
``k`` covers ``[k * bin_um, (k + 1) * bin_um)`` of arclength, and a cilium
of centerline length ``L`` has ``ceil(L / bin_um)`` of them, the last
spanning only what remains, ``L - k * bin_um``. ``per_cilium_profiles.csv``
holds one row per bin and readout, at ``arclength_um`` equal to the bin's
start, and the bin's span under ``bin_span_um``. Bins are written only for a
cilium whose base the specimen determined.

The x axis is micrometres from the base, so bin ``k`` of every cilium is the
same stretch of cilium whatever the cilium's length; a fraction of length is
not used. A cilium *has* bin ``k`` when it reaches it and its readout there
is not blank (the mean of an empty bin is blank; so is every subtracted value
of a cilium whose background ring was empty). A well is a replicate. The
reduction is described in :func:`reduce_binned_profiles`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from ciliascope.analysis.clipping import grown_region_clipped, ring_median_at_clip
from ciliascope.contracts.background_subtracted_scalars import binned_profile_outcome_columns
from ciliascope.contracts.measurement_output import BASE_DESIGNATION_SOURCE_COLUMN
from ciliascope.contracts.measurement_profile import (
    FALLBACK_BASE_DESIGNATION_SOURCE,
    row_is_excluded,
)

from .profile_reduction import (
    BIN_SPAN_MEASUREMENT_ID,
    PER_CILIUM_TABLE_ROLE,
    PROFILE_TABLE_ROLE,
    TableReader,
    _group_rank,
    _oriented_cilium_ids,
    _read_rows,
)

if TYPE_CHECKING:
    from .run_folder import RunFolder

BINNED_READOUT_IDS: tuple[str, ...] = (
    "binned_mean_subtracted_au",
    "binned_total_subtracted_au",
    "binned_mean_au",
    "binned_total_au",
)
"""The bin readouts a profile is drawn of, in the order they are offered."""

SUBTRACTED_BINNED_READOUT_IDS: tuple[str, ...] = (
    "binned_mean_subtracted_au",
    "binned_total_subtracted_au",
)
"""The bin readouts with the cilium's ring background taken off."""

BIN_SPAN_ID = BIN_SPAN_MEASUREMENT_ID
"""The ``measurement_id`` of a bin's span along the centerline, in micrometres."""

_RELATIVE_TOLERANCE = 1e-6
"""How far, relative to their size, two bin starts or widths may differ and still be one."""


@dataclass(frozen=True)
class WellBins:
    """One well's profile: per bin, the median over its cilia that have the bin.

    Every array runs over the reduction's bins; a bin no cilium of the well
    has is ``nan`` in ``value`` and ``span_um`` and zero in the counts.

    Attributes
    ----------
    group, replicate : str
        The well's condition and replicate label.
    value : np.ndarray
        Per bin, the median of the readout over the well's cilia that have
        the bin.
    span_um : np.ndarray
        Per bin, the longest span in micrometres among those cilia.
    cilium_count : np.ndarray
        Per bin, the number of cilia that have it.
    clipped_cilium_count : np.ndarray
        Per bin, how many of those cilia are counted as clipped.
    clipped_cilia : int
        Cilia of the well counted as clipped.
    image_count : int
        Images that contributed cilia to the well.

    ``cilia``, ``counted`` and ``assumed`` are described where they are
    declared.
    """

    group: str
    replicate: str
    value: np.ndarray
    span_um: np.ndarray
    cilium_count: np.ndarray
    clipped_cilium_count: np.ndarray
    cilia: int
    """Cilia of the well that have at least one bin."""
    clipped_cilia: int
    image_count: int
    counted: bool = True
    """The well enters its condition's mean and band; an uncounted well is drawn alone."""
    assumed: bool = False
    """The well is its group's assumed replicate, not a declared one."""


@dataclass(frozen=True)
class ConditionBins:
    """One condition's profile: per bin, the mean over its counted wells that have the bin.

    ``ci_low`` and ``ci_high`` are ``nan`` where fewer than two wells have
    the bin; ``mean`` and ``span_um`` where none has it.

    Attributes
    ----------
    group : str
        The condition.
    mean, ci_low, ci_high : np.ndarray
        Per bin, the mean over counted wells and its t-interval bounds.
    span_um : np.ndarray
        Per bin, the longest well span in micrometres.
    well_count : np.ndarray
        Per bin, the counted wells that have it.
    cilium_count, clipped_cilium_count : np.ndarray
        Per bin, the counted wells' cilia behind it, and how many of them
        are counted as clipped.
    wells, cilia, clipped_cilia : int
        Totals over the counted wells.
    """

    group: str
    mean: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    span_um: np.ndarray
    well_count: np.ndarray
    cilium_count: np.ndarray
    clipped_cilium_count: np.ndarray
    wells: int
    cilia: int
    clipped_cilia: int


@dataclass(frozen=True)
class BinnedProfileReduction:
    """One marker's bin readout reduced per well and per condition.

    Attributes
    ----------
    marker_id : str
        The marker whose bins were read.
    readout_id : str
        One of :data:`BINNED_READOUT_IDS`.
    wells : Mapping[tuple of str, WellBins]
        Every well with at least one cilium that has a bin, keyed
        ``(group, replicate)``, counted or not.
    conditions : Mapping[str, ConditionBins]
        Each condition with at least one counted well.

    The other fields are described where they are declared.
    """

    marker_id: str
    readout_id: str
    start_um: np.ndarray
    """Each bin's start, micrometres from the base."""
    wells: Mapping[tuple[str, str], WellBins]
    conditions: Mapping[str, ConditionBins]
    excluded_unoriented_cilia: int = 0
    """Cilia whose base was fixed by the tie-break rather than the specimen;
    measurement writes them no bins, since their profile has no direction."""
    excluded_malformed_cilia: int = 0
    """Cilia with a bin value that is not a finite number."""
    excluded_by_measurement_cilia: int = 0
    """Cilia with bins that the measurement left out of every statistic."""
    excluded_by_measurement_by_group: Mapping[str, int] = field(default_factory=dict)
    """The same cilia by condition, over the wells the condition's mean counts."""
    cilia_without_bins: int = 0
    """Oriented, included cilia with no value in any bin of this readout
    (no bins written, or every one blank); their binned-profile status in
    ``per_cilium.csv`` says why."""

    @property
    def bin_um(self) -> float | None:
        """The bins' width; ``None`` when no bin past the first was reached."""

        return float(self.start_um[1]) if self.start_um.size >= 2 else None


def _number(text: object, path: Path, line: int, what: str) -> float | None:
    """A cell as a float, ``None`` when blank; a cell that is not a number is refused."""

    raw = text.strip() if isinstance(text, str) else text
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{path}:{line}: {what} is not a number ({raw!r})") from err


_Bins = dict[float, dict[str, float | None]]


def _read_bins(
    rows: Sequence[Mapping[str, str]], path: Path, marker_id: str, readout_id: str
) -> dict[str, _Bins]:
    """Each cilium's bins of one marker: by bin start, the span and the readout's value."""

    by_cilium: dict[str, _Bins] = {}
    for line, row in enumerate(rows, start=2):
        if row.get("marker_id") != marker_id:
            continue
        measurement_id = row.get("measurement_id")
        if measurement_id not in (BIN_SPAN_ID, readout_id):
            continue
        cilium_id = row.get("cilium_id")
        if not cilium_id:
            raise ValueError(f"{path}:{line}: a bin row lacks a cilium id")
        start = _number(row.get("arclength_um"), path, line, "a bin start")
        if start is None:
            raise ValueError(f"{path}:{line}: a bin row has no start")
        entry = by_cilium.setdefault(str(cilium_id), {}).setdefault(start, {})
        if measurement_id in entry:
            raise ValueError(
                f"{path}:{line}: cilium {cilium_id} has {measurement_id} twice for the "
                f"{marker_id} bin starting at {start!r} um"
            )
        entry[measurement_id] = _number(row.get("value"), path, line, measurement_id)
    return by_cilium


def _clipping_marker(row: Mapping[str, str], marker_id: str) -> str | None:
    """The suffix ``marker_id``'s clipping columns carry in one per-cilium row.

    A declared marker writes ``binned_profile__<marker_id>_status``; the
    channel the cilia were segmented on writes the unsuffixed columns and
    names its marker in ``image_channel_marker_id``.
    """

    if binned_profile_outcome_columns(marker_id)[0] in row:
        return marker_id
    segmented = (row.get("image_channel_marker_id") or "").strip()
    if segmented and segmented != marker_id:
        raise ValueError(
            f"cilium {row.get('cilium_id')} has {marker_id} bins, but {marker_id} is neither "
            f"a declared marker of its row nor its segmentation channel ({segmented})"
        )
    return None


@dataclass
class _Cilium:
    """One included cilium's values by bin index, its spans and whether it is clipped."""

    values: dict[int, float]
    spans: dict[int, float]
    clipped: bool


def _bin_width(cilia: Sequence[_Bins]) -> float | None:
    """The one width every cilium's second bin starts at; ``None`` if no cilium has two.

    Measurement bins every cilium of a run at one width; runs measured with
    different widths have bins that do not line up, and are refused.
    """

    widths: list[float] = []
    for bins in cilia:
        starts = sorted(bins)
        if len(starts) < 2:
            continue
        width = starts[1] - starts[0]
        if not any(math.isclose(width, seen, rel_tol=_RELATIVE_TOLERANCE) for seen in widths):
            widths.append(width)
    if len(widths) > 1:
        listed = ", ".join(f"{width:g}" for width in sorted(widths))
        raise ValueError(
            f"the cilia were binned at different widths ({listed} um), so their bins do "
            "not line up; compare runs measured with one bin width"
        )
    return widths[0] if widths else None


def _index(start: float, width: float | None, cilium_id: str) -> int:
    if width is None:
        if start != 0.0:
            raise ValueError(f"cilium {cilium_id} has one bin and it does not start at the base")
        return 0
    index = round(start / width)
    if index < 0 or not math.isclose(start, index * width, rel_tol=_RELATIVE_TOLERANCE, abs_tol=1e-12):
        raise ValueError(
            f"cilium {cilium_id} has a bin starting at {start!r} um, which is not a whole "
            f"number of {width:g} um bins from the base"
        )
    return index


def _well_bins(
    key: tuple[str, str],
    cilia: Sequence[_Cilium],
    bin_count: int,
    images: int,
    counted: bool,
    assumed: bool,
) -> WellBins:
    value = np.full(bin_count, np.nan)
    span = np.full(bin_count, np.nan)
    count = np.zeros(bin_count, dtype=np.int64)
    clipped = np.zeros(bin_count, dtype=np.int64)
    for index in range(bin_count):
        having = [cilium for cilium in cilia if index in cilium.values]
        if not having:
            continue
        value[index] = float(np.median([cilium.values[index] for cilium in having]))
        span[index] = max(cilium.spans[index] for cilium in having)
        count[index] = len(having)
        clipped[index] = sum(cilium.clipped for cilium in having)
    return WellBins(
        key[0],
        key[1],
        value,
        span,
        count,
        clipped,
        len(cilia),
        sum(cilium.clipped for cilium in cilia),
        images,
        counted,
        assumed,
    )


def _condition_bins(group: str, members: Sequence[WellBins], confidence: float) -> ConditionBins:
    stack = np.stack([well.value for well in members])
    present = np.isfinite(stack)
    well_count = present.sum(axis=0)
    bin_count = stack.shape[1]
    mean = np.full(bin_count, np.nan)
    low = np.full(bin_count, np.nan)
    high = np.full(bin_count, np.nan)
    for index in range(bin_count):
        values = stack[present[:, index], index]
        if values.size == 0:
            continue
        mean[index] = float(values.mean())
        if values.size >= 2:
            sd = float(values.std(ddof=1))
            half = (
                float(stats.t.ppf(0.5 + confidence / 2.0, df=values.size - 1))
                * sd
                / math.sqrt(values.size)
            )
            low[index], high[index] = mean[index] - half, mean[index] + half
    spans = np.stack([well.span_um for well in members])
    span = np.full(bin_count, np.nan)
    for index in range(bin_count):
        having = spans[present[:, index], index]
        if having.size:
            span[index] = float(having.max())
    return ConditionBins(
        group,
        mean,
        low,
        high,
        span,
        well_count.astype(np.int64),
        sum(well.cilium_count for well in members),
        sum(well.clipped_cilium_count for well in members),
        len(members),
        sum(well.cilia for well in members),
        sum(well.clipped_cilia for well in members),
    )


def reduce_binned_profiles(
    runs: Sequence[RunFolder],
    assignment: Mapping[tuple[str, str], tuple[str, str]],
    *,
    marker_id: str,
    readout_id: str,
    confidence: float = 0.95,
    rows_for: TableReader | None = None,
    uncounted_wells: frozenset[tuple[str, str]] = frozenset(),
    assumed_wells: frozenset[tuple[str, str]] = frozenset(),
    group_order: Sequence[str] = (),
) -> BinnedProfileReduction:
    """For each base-to-tip bin, take the median over cilia within wells and the mean
    over counted wells. Use pointwise t intervals with at least two wells. No bin is
    tested. Spans in µm follow the longest contributor. Width and alignment must
    agree within 1e−6 relative tolerance.

    Count only eligible, oriented cilia with finite values in that bin. Flag possible
    clipping across all bins of a contributing cilium because the evidence covers the
    grown region. Include ring clipping for background-subtracted values.
    """

    if readout_id not in BINNED_READOUT_IDS:
        raise ValueError(f"{readout_id!r} is not a bin readout")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    read = _read_rows if rows_for is None else rows_for
    unoriented = 0
    malformed = 0
    left_out = 0
    left_out_by_group: dict[str, int] = {}
    without_bins = 0
    # First every included cilium's bins, keyed by start; the common width
    # turns starts into bin indices once all are read.
    found: list[tuple[tuple[str, str], tuple[str, str], str, _Bins, bool]] = []
    for run in runs:
        for image in run.images:
            key = assignment.get((run.run_id, image.sample_id))
            path = image.artifact_paths.get(PROFILE_TABLE_ROLE)
            per_cilium = image.artifact_paths.get(PER_CILIUM_TABLE_ROLE)
            if key is None or path is None:
                continue
            # Without a per-cilium table no cilium has a base or an
            # exclusion to vouch for its bins; each is counted as unoriented.
            cilium_rows = (
                read(per_cilium)
                if per_cilium is not None and Path(per_cilium).is_file()
                else ()
            )
            oriented = _oriented_cilium_ids(cilium_rows)
            bins_by_cilium = _read_bins(read(path), Path(path), marker_id, readout_id)
            for row in cilium_rows:
                cilium_id = str(row.get("cilium_id"))
                bins = bins_by_cilium.pop(cilium_id, {})
                if row_is_excluded(row):
                    if bins:
                        left_out += 1
                        if key not in uncounted_wells:
                            left_out_by_group[key[0]] = left_out_by_group.get(key[0], 0) + 1
                    continue
                source = (row.get(BASE_DESIGNATION_SOURCE_COLUMN) or "").strip()
                if cilium_id not in oriented:
                    if bins or source == FALLBACK_BASE_DESIGNATION_SOURCE:
                        unoriented += 1
                    else:
                        without_bins += 1
                    continue
                if not any(entry.get(readout_id) is not None for entry in bins.values()):
                    without_bins += 1
                    continue
                values = [
                    value
                    for entry in bins.values()
                    for value in (entry.get(readout_id), entry.get(BIN_SPAN_ID))
                    if value is not None
                ]
                if not all(math.isfinite(value) for value in values) or any(
                    entry.get(BIN_SPAN_ID) is None for entry in bins.values()
                ):
                    malformed += 1
                    continue
                clipping_marker = _clipping_marker(row, marker_id)
                # A subtracted bin also takes the ring median away; a ring
                # median at the clip value is only a lower bound, so the bin
                # is open on both sides even with no clipped pixel of its own.
                clipped = grown_region_clipped(row, clipping_marker) or (
                    readout_id in SUBTRACTED_BINNED_READOUT_IDS
                    and ring_median_at_clip(row, clipping_marker)
                )
                found.append((key, (run.run_id, image.sample_id), cilium_id, bins, clipped))
            # Bins of a cilium the per-cilium table does not list have no
            # base or exclusion to vouch for them.
            unoriented += len(bins_by_cilium)

    width = _bin_width([bins for _key, _image, _cilium, bins, _clipped in found])
    per_well: dict[tuple[str, str], list[_Cilium]] = {}
    images_per_well: dict[tuple[str, str], set[tuple[str, str]]] = {}
    bin_count = 0
    for key, image_key, cilium_id, bins, clipped in found:
        values: dict[int, float] = {}
        spans: dict[int, float] = {}
        for start, entry in bins.items():
            index = _index(start, width, cilium_id)
            spans[index] = float(entry[BIN_SPAN_ID])  # type: ignore[arg-type]
            value = entry.get(readout_id)
            if value is not None:
                values[index] = float(value)
        bin_count = max(bin_count, max(values) + 1)
        per_well.setdefault(key, []).append(_Cilium(values, spans, clipped))
        images_per_well.setdefault(key, set()).add(image_key)
    start_um = np.arange(bin_count, dtype=np.float64) * (width if width is not None else 0.0)

    wells = {
        key: _well_bins(
            key,
            cilia,
            bin_count,
            len(images_per_well[key]),
            key not in uncounted_wells,
            key in assumed_wells,
        )
        for key, cilia in sorted(
            per_well.items(), key=lambda item: _group_rank(item[0][0], group_order)
        )
    }
    by_group: dict[str, list[WellBins]] = {}
    for well in wells.values():
        if well.counted:
            by_group.setdefault(well.group, []).append(well)
    ordered = (
        *(group for group in group_order if group in by_group),
        *(group for group in by_group if group not in group_order),
    )
    conditions = {
        group: _condition_bins(group, by_group[group], confidence) for group in ordered
    }
    return BinnedProfileReduction(
        marker_id,
        readout_id,
        start_um,
        wells,
        conditions,
        unoriented,
        malformed,
        left_out,
        dict(
            sorted(
                left_out_by_group.items(),
                key=lambda item: (_group_rank(item[0], group_order), item[0]),
            )
        ),
        without_bins,
    )


__all__ = [
    "BINNED_READOUT_IDS",
    "BIN_SPAN_ID",
    "BinnedProfileReduction",
    "ConditionBins",
    "WellBins",
    "reduce_binned_profiles",
]
