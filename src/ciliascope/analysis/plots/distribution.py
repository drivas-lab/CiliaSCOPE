"""SuperPlot figures for cohort-level per-object measurements."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass
from typing import cast

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path

from ciliascope.analysis.inference_units import object_noun
from ciliascope.analysis.plots._common import (
    _condition_tick_labels,
    canonical_table,
    rows_from_mappings,
)
from ciliascope.analysis.plots.style import (
    OKABE_ITO_COLORS,
    REDUNDANT_MARKERS,
    apply_ciliascope_style,
)
from ciliascope.analysis.unit_means import unit_means
from ciliascope.contracts.validators import require_text_without_control_chars

# The identity fields every distribution row carries, in canonical order.
# The last of them names the measured object and is supplied by the caller,
# because which object a distribution is over follows the quantity: a cilium
# length is one value per cilium and a nucleus shape one value per nucleus.
_CANONICAL_HEADER_PREFIX = (
    "condition",
    "biological_replicate_id",
    "sample_id",
)
DEFAULT_OBJECT_ID_COLUMN = "cilium_id"


@dataclass(frozen=True)
class DistributionRow:
    """One validated per-object value for a cohort distribution figure.

    Attributes
    ----------
    condition : str
        Experimental group.
    biological_replicate_id : str
        Replicate within the condition.
    sample_id : str
        Field or sample identifier.
    object_id : str
        Identifier within the sample.
    value : float
        Finite measurement in the chosen column’s units.
    """

    condition: str
    biological_replicate_id: str
    sample_id: str
    object_id: str
    value: float


@dataclass(frozen=True)
class DistributionTable:
    """Deterministic distribution table and summary values.

    Attributes
    ----------
    value_key : str
        Measurement column.
    object_id_column : str
        Object identity column.
    rows : tuple[DistributionRow, ...]
        Validated measurements in input order.
    condition_order : tuple[str, ...]
        Display order including named empty conditions.
    table_sha256 : str
        Digest of the canonical table in identity order.
    replicate_means : dict[tuple[str, str], float]
        Object means by condition and biological replicate.
    condition_means : dict[str, float]
        Mean of replicate means by condition, weighting each replicate equally.
    """

    value_key: str
    object_id_column: str
    rows: tuple[DistributionRow, ...]
    condition_order: tuple[str, ...]
    table_sha256: str
    replicate_means: dict[tuple[str, str], float]
    condition_means: dict[str, float]


@dataclass(frozen=True)
class DistributionFigure:
    """Rendered SuperPlot plus the table it visualizes.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure.
    axes : dict[str, Axes]
        Axis keyed by ``superplot``.
    table : DistributionTable
        Validated input and arithmetic summaries.
    """

    figure: Figure
    axes: dict[str, Axes]
    table: DistributionTable


def build_distribution_table(
    rows: Sequence[Mapping[str, object]],
    value_key: str,
    *,
    condition_order: Sequence[str] | None = None,
    object_id_column: str = DEFAULT_OBJECT_ID_COLUMN,
) -> DistributionTable:
    """Average objects within replicates and weight replicates equally within
    conditions. Reject repeated sample and object pairs. Keep unobserved conditions
    in a supplied display order. Hash rows in canonical identity order.
    """

    if not rows:
        raise ValueError("rows must be non-empty")
    if isinstance(rows, Mapping):
        raise TypeError("rows must be a sequence of row mappings")
    require_text_without_control_chars(value_key, "value_key")
    require_text_without_control_chars(object_id_column, "object_id_column")
    # Refuses an identity column that names no declared object or field level,
    # and names the object for the duplicate-identity refusal.
    object_singular = object_noun(object_id_column)

    # The object-identity column and the measured-value column are named by the
    # caller, so the row type's fixed ``object_id`` and ``value`` fields are
    # filled from whichever columns this table declares.
    validated = rows_from_mappings(
        rows,
        text_fields=(*_CANONICAL_HEADER_PREFIX, object_id_column),
        numeric_fields=(value_key,),
        build=lambda fields: DistributionRow(
            condition=cast(str, fields["condition"]),
            biological_replicate_id=cast(str, fields["biological_replicate_id"]),
            sample_id=cast(str, fields["sample_id"]),
            object_id=cast(str, fields[object_id_column]),
            value=cast(float, fields[value_key]),
        ),
    )
    _reject_duplicate_object_identities(validated, object_id_column, object_singular)
    resolved_condition_order = _resolve_condition_order(validated, condition_order)
    canonical = _canonical_table(validated, value_key, object_id_column)
    return DistributionTable(
        value_key=value_key,
        object_id_column=object_id_column,
        rows=validated,
        condition_order=resolved_condition_order,
        table_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        replicate_means=_replicate_means(validated),
        condition_means=_condition_means_from_replicates(validated),
    )


def render_superplot_figure(
    rows: Sequence[Mapping[str, object]],
    *,
    value_key: str,
    value_label: str,
    condition_order: Sequence[str],
    object_id_column: str = DEFAULT_OBJECT_ID_COLUMN,
    replicate_values: Mapping[tuple[str, str], float] | None = None,
    replicate_label: str | None = None,
    condition_values: Mapping[str, float] | None = None,
    axis: Axes | None = None,
    shared_replicates: frozenset[str] = frozenset(),
    linked_replicates: frozenset[str] = frozenset(),
    clipped_objects: Mapping[tuple[str, str], tuple[bool, bool]] | None = None,
) -> DistributionFigure:
    """Render one SuperPlot. Display overrides leave the returned arithmetic summaries
    unchanged. Shared replicates retain their style across conditions and links stop
    at missing values. Arrows mark open clipping bounds.
    """

    require_text_without_control_chars(value_label, "value_label")
    table = build_distribution_table(
        rows,
        value_key,
        condition_order=condition_order,
        object_id_column=object_id_column,
    )
    apply_ciliascope_style(column_width="single", aspect_ratio=0.75)
    if axis is None:
        figure = Figure(constrained_layout=True)
        axis = figure.subplots()
    else:
        figure = axis.figure
    _draw_superplot(
        axis,
        table,
        value_label,
        replicate_values=replicate_values,
        replicate_label=replicate_label,
        condition_values=condition_values,
        shared_replicates=shared_replicates,
        linked_replicates=linked_replicates,
        clipped_objects=clipped_objects,
    )
    return DistributionFigure(figure=figure, axes={"superplot": axis}, table=table)


def _reject_duplicate_object_identities(
    rows: tuple[DistributionRow, ...],
    object_id_column: str,
    object_singular: str,
) -> None:
    seen: set[tuple[str, str]] = set()
    for row in rows:
        identity = (row.sample_id, row.object_id)
        if identity in seen:
            raise ValueError(
                f"rows must contain unique per-{object_singular} "
                f"sample_id/{object_id_column} identities"
            )
        seen.add(identity)


def _resolve_condition_order(
    rows: tuple[DistributionRow, ...],
    condition_order: Sequence[str] | None,
) -> tuple[str, ...]:
    present = frozenset(row.condition for row in rows)
    if condition_order is None:
        return tuple(sorted(present))

    resolved = tuple(require_text_without_control_chars(value, "condition_order") for value in condition_order)
    if len(set(resolved)) != len(resolved):
        raise ValueError("condition_order must not contain duplicate conditions")
    missing = present.difference(resolved)
    if missing:
        raise ValueError(
            "condition_order must name every observed condition; missing "
            f"{sorted(missing)}"
        )
    # A condition named in the order with no observations keeps its place. A
    # group whose images held no objects is still a group in the design; it
    # is drawn as an empty position under its own label, not made a reason to
    # refuse the whole figure.
    return resolved


def _canonical_table(
    rows: tuple[DistributionRow, ...],
    value_key: str,
    object_id_column: str,
) -> str:
    ordered = sorted(
        rows,
        key=lambda item: (
            item.condition,
            item.biological_replicate_id,
            item.sample_id,
            item.object_id,
        ),
    )
    return canonical_table(
        (*_CANONICAL_HEADER_PREFIX, object_id_column, value_key),
        (astuple(row) for row in ordered),
    )


def _replicate_means(rows: tuple[DistributionRow, ...]) -> dict[tuple[str, str], float]:
    return unit_means(((row.condition, row.biological_replicate_id), row.value) for row in rows)


def _condition_means_from_replicates(
    rows: tuple[DistributionRow, ...],
) -> dict[str, float]:
    return _condition_means(_replicate_means(rows))


def _condition_means(replicate_values: Mapping[tuple[str, str], float]) -> dict[str, float]:
    """Each condition's bar: the mean of its replicate values, one per replicate."""

    return unit_means((condition, value) for (condition, _), value in replicate_values.items())


def _row_sort_key(row: DistributionRow) -> tuple[str, str, str, str]:
    return (
        row.condition,
        row.biological_replicate_id,
        row.sample_id,
        row.object_id,
    )


def _rows_for_condition(
    table: DistributionTable,
    condition: str,
) -> tuple[DistributionRow, ...]:
    return tuple(
        sorted(
            (row for row in table.rows if row.condition == condition),
            key=_row_sort_key,
        )
    )


ReplicateKey = tuple[str | None, str]
"""Colour and marker key, ``(condition, replicate)`` within a condition
or ``(None, replicate)`` across conditions."""


def _replicate_keys(
    table: DistributionTable,
    replicate_values: Mapping[tuple[str, str], float],
    shared_replicates: frozenset[str],
) -> tuple[ReplicateKey, ...]:
    """One key per distinct replicate drawn: those with objects and those with only a value.

    A supplied replicate value can belong to a replicate none of whose objects
    is drawn, and it still needs its own colour and marker. Shared labels come
    first in label order, then each condition's own replicates in display
    order.
    """

    order = {condition: index for index, condition in enumerate(table.condition_order)}
    drawn = {(row.condition, row.biological_replicate_id) for row in table.rows} | set(
        replicate_values
    )
    keys = {_key_for(condition, replicate, shared_replicates) for condition, replicate in drawn}
    return tuple(
        sorted(keys, key=lambda key: (-1 if key[0] is None else order[key[0]], key[1]))
    )


def _key_for(condition: str, replicate: str, shared_replicates: frozenset[str]) -> ReplicateKey:
    return (None, replicate) if replicate in shared_replicates else (condition, replicate)


def _replicate_color_map(replicate_ids: tuple[ReplicateKey, ...]) -> dict[ReplicateKey, str]:
    return {
        replicate_id: OKABE_ITO_COLORS[index % len(OKABE_ITO_COLORS)]
        for index, replicate_id in enumerate(replicate_ids)
    }


def _replicate_marker_map(replicate_ids: tuple[ReplicateKey, ...]) -> dict[ReplicateKey, str]:
    # Colour and marker advance together so each replicate differs in both
    # (the marker is the colour-blind-safe redundancy). Once the colours wrap
    # the marker sequence is shifted by one, so the ninth replicate is the
    # first colour with the second marker rather than a repeat of the first
    # pair; the pairs stay distinct for colours times markers replicates.
    colour_count = len(OKABE_ITO_COLORS)
    return {
        replicate_id: REDUNDANT_MARKERS[(index + index // colour_count) % len(REDUNDANT_MARKERS)]
        for index, replicate_id in enumerate(replicate_ids)
    }


def _draw_superplot(
    axis: Axes,
    table: DistributionTable,
    value_label: str,
    *,
    replicate_values: Mapping[tuple[str, str], float] | None = None,
    replicate_label: str | None = None,
    condition_values: Mapping[str, float] | None = None,
    shared_replicates: frozenset[str] = frozenset(),
    linked_replicates: frozenset[str] = frozenset(),
    clipped_objects: Mapping[tuple[str, str], tuple[bool, bool]] | None = None,
) -> None:
    clipped_objects = clipped_objects or {}
    plotted_replicates = table.replicate_means if replicate_values is None else replicate_values
    clipped_points: dict[bool, list[tuple[float, float]]] = {True: [], False: []}
    x_positions = list(range(len(table.condition_order)))
    replicate_bars = _condition_means(plotted_replicates)

    def bar_height(condition: str) -> float:
        if condition_values is not None and condition in condition_values:
            return condition_values[condition]
        # A condition with no replicate value gets no bar; its position and
        # label stay so the reader sees the group and that it was empty.
        return replicate_bars.get(condition, float("nan"))

    axis.bar(
        x_positions,
        [bar_height(condition) for condition in table.condition_order],
        color="none",
        edgecolor="black",
        linewidth=1.0,
        zorder=1,
    )
    replicate_ids = _replicate_keys(table, plotted_replicates, shared_replicates)
    replicate_colors = _replicate_color_map(replicate_ids)
    replicate_markers = _replicate_marker_map(replicate_ids)
    marker_positions: dict[tuple[str, str], tuple[float, float]] = {}
    value_span = _finite_span(row.value for row in table.rows)
    swarms = {
        condition: _swarm_offsets(
            [row.value for row in _rows_for_condition(table, condition)],
            value_span,
            half_width=0.3,
        )
        for condition in table.condition_order
    }
    object_size = _object_marker_size(max((swarm.crowded for swarm in swarms.values()), default=0))
    for condition_index, condition in enumerate(table.condition_order):
        condition_rows = _rows_for_condition(table, condition)
        swarm = swarms[condition].offsets
        # A few scatter calls per replicate, not one per object: every call
        # adds a collection and re-runs autoscale over all of them, so
        # per-object calls are quadratic and a cohort of a few thousand cilia
        # takes minutes to draw. Colour and marker are per replicate, so
        # batching by replicate draws exactly the same points.
        points_by_replicate: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row, offset in zip(condition_rows, swarm, strict=True):
            point = (condition_index + offset, row.value)
            points_by_replicate[row.biological_replicate_id].append(point)
            above, below = clipped_objects.get((row.sample_id, row.object_id), (False, False))
            if above:
                clipped_points[True].append(point)
            if below:
                clipped_points[False].append(point)
        # Each replicate is drawn in interleaved layers, every replicate's
        # first layer before any replicate's second, so where a crowded swarm
        # overlaps, no one replicate (the last drawn) covers all the others.
        for layer in range(OBJECT_POINT_LAYERS):
            for replicate_id, points in points_by_replicate.items():
                layer_points = points[layer::OBJECT_POINT_LAYERS]
                if not layer_points:
                    continue
                key = _key_for(condition, replicate_id, shared_replicates)
                axis.scatter(
                    [x for x, _ in layer_points],
                    [y for _, y in layer_points],
                    s=object_size,
                    color=replicate_colors[key],
                    marker=replicate_markers[key],
                    alpha=0.75,
                    zorder=2,
                    gid=OBJECT_POINT_GID,
                )
        replicate_mean_items = sorted(
            (item for item in plotted_replicates.items() if item[0][0] == condition),
            key=lambda item: item[0],
        )
        for mean_index, ((_, replicate_id), mean_value) in enumerate(replicate_mean_items):
            key = _key_for(condition, replicate_id, shared_replicates)
            x = condition_index + _offset(mean_index, len(replicate_mean_items), scale=0.12)
            marker_positions[(condition, replicate_id)] = (x, mean_value)
            axis.scatter(
                x,
                mean_value,
                s=90,
                color=replicate_colors[key],
                marker=replicate_markers[key],
                edgecolor="black",
                linewidth=0.7,
                zorder=3,
            )
    # One collection per direction, above every replicate's points so an
    # arrow is never hidden under a neighbour's marker.
    for above, points in clipped_points.items():
        if points:
            axis.scatter(
                [x for x, _ in points],
                [y for _, y in points],
                # Six times the object's area: the shaft reaches about three
                # quarters of a marker past the object's own marker.
                s=object_size * 6.0,
                marker=_CLIPPED_ARROWS[above],
                facecolors="none",
                edgecolors="black",
                linewidths=0.8,
                zorder=2.6,
                gid=CLIPPED_POINT_GIDS[above],
            )
    _link_replicates(
        axis, table, marker_positions, linked_replicates, shared_replicates, replicate_colors
    )
    _format_condition_axis(axis, table, value_label)
    # Replicate markers are drawn at their value; without a margin a marker
    # at the axis extreme sits half outside the frame.
    axis.margins(y=0.1)
    _add_replicate_legend(
        axis,
        replicate_colors,
        replicate_markers,
        unit_label=(
            "Replicate mean"
            if replicate_values is None
            else (replicate_label or "Replicate rate")
        ),
        clipped_sides=tuple(above for above, points in clipped_points.items() if points),
    )
    axis.set_title("SuperPlot")


OBJECT_POINT_LAYERS = 8
"""How many interleaved layers each replicate's object points are drawn in."""

OBJECT_POINT_GID = "object-point"
"""The gid of each collection of per-object points."""

REPLICATE_LINK_GID = "replicate-link"
"""The gid of each line joining one experiment's replicate markers."""

CLIPPED_POINT_GIDS = {True: "clipped-above", False: "clipped-below"}
"""The gid of the arrows marking objects whose true value can lie above
(``True``) or below (``False``) the one drawn."""

CLIPPED_LEGEND_LABELS = {
    True: "clipped: true value\nat least this",
    False: "clipped: true value\nat most this",
}
"""The legend's words for each arrow, folded to the legend's width."""


def _arrow(direction: float) -> Path:
    """An arrow starting at the data point, pointing up (``1``) or down (``-1``).

    A custom marker is scaled about the origin, which stays at the data
    point, so the shaft starts on the object's own marker.
    """

    tip = 1.0 * direction
    head = 0.6 * direction
    return Path(
        [(0.0, 0.0), (0.0, tip), (-0.35, head), (0.0, tip), (0.35, head)],
        [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO, Path.LINETO],
    )


_CLIPPED_ARROWS = {True: _arrow(1.0), False: _arrow(-1.0)}


def _link_replicates(
    axis: Axes,
    table: DistributionTable,
    marker_positions: Mapping[tuple[str, str], tuple[float, float]],
    linked_replicates: frozenset[str],
    shared_replicates: frozenset[str],
    replicate_colors: Mapping[ReplicateKey, str],
) -> None:
    """Join each linked label's replicate markers from one condition to the next.

    Only neighbours in display order are joined, so a condition missing the
    label leaves a gap instead of a line drawn across it.
    """

    for label in sorted(linked_replicates):
        for left, right in zip(table.condition_order, table.condition_order[1:], strict=False):
            start = marker_positions.get((left, label))
            end = marker_positions.get((right, label))
            if start is None or end is None:
                continue
            axis.plot(
                (start[0], end[0]),
                (start[1], end[1]),
                color=replicate_colors[_key_for(left, label, shared_replicates)],
                linewidth=0.9,
                alpha=0.8,
                marker="none",
                zorder=2.5,
                gid=REPLICATE_LINK_GID,
            )


_LEGEND_ROWS_PER_COLUMN = 8
_LEGEND_LABEL_WIDTH = 24


def _legend_label(replicate_id: str) -> str:
    """A replicate id folded to a fixed width so a long name widens nothing.

    Replicate ids are the scientist's own labels and are kept whole; a slide
    name of forty characters is broken into lines rather than cut.
    """

    return "\n".join(
        replicate_id[start : start + _LEGEND_LABEL_WIDTH]
        for start in range(0, len(replicate_id), _LEGEND_LABEL_WIDTH)
    ) or replicate_id


def _key_label(key: ReplicateKey, keys: Sequence[ReplicateKey]) -> str:
    """A replicate's legend name: its label, with its condition when the label recurs unshared."""

    condition, replicate = key
    if condition is None or sum(other[1] == replicate for other in keys) == 1:
        return replicate
    return f"{replicate} ({condition})"


def _add_replicate_legend(
    axis: Axes,
    replicate_colors: Mapping[ReplicateKey, str],
    replicate_markers: Mapping[ReplicateKey, str],
    *,
    unit_label: str,
    clipped_sides: tuple[bool, ...] = (),
) -> None:
    """Name each replicate's colour and shape beside the axes.

    Colour and marker carry the replicate identity, and a reader cannot
    recover which is which from the points alone. The legend sits outside
    the axes so it never covers a point and folds into a new column every
    eight replicates so it never runs off the figure. The large outlined
    symbol, a replicate's mean or its rate, is explained in a second block
    beneath so it is not read as a replicate of that name, and with it the
    arrow of each direction clipping leaves objects open in.
    """

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=replicate_markers[replicate_id],
            color=replicate_colors[replicate_id],
            markersize=6,
            label=_legend_label(_key_label(replicate_id, tuple(replicate_colors))),
        )
        for replicate_id in replicate_colors
    ]
    replicates = axis.legend(
        handles=handles,
        title="Replicate",
        ncol=1 + (len(handles) - 1) // _LEGEND_ROWS_PER_COLUMN,
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    axis.add_artist(replicates)
    # add_artist clips an artist to the axes, and the layout then counts only
    # the part inside them; unclipped, the layout leaves room for the whole
    # legend, so a second column is not cut off at the figure's edge.
    replicates.set_clip_on(False)
    axis.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=0.7,
                markersize=9,
                label=f"{unit_label}\n(large, outlined)",
            ),
            *(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=_CLIPPED_ARROWS[above],
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=14,
                    label=CLIPPED_LEGEND_LABELS[above],
                )
                for above in clipped_sides
            ),
        ],
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(1.01, 0.0),
        borderaxespad=0.0,
    )


def _format_condition_axis(
    axis: Axes,
    table: DistributionTable,
    value_label: str,
) -> None:
    positions = list(range(len(table.condition_order)))
    axis.set_xticks(positions)
    axis.set_xticklabels(_condition_tick_labels(table.condition_order))
    if positions:
        # A group with nothing drawn adds no artist for autoscaling to see,
        # so its slot at the end of the axis would sit on the frame edge.
        axis.set_xlim(positions[0] - 0.5, positions[-1] + 0.5)
    axis.tick_params(axis="x", labelsize=8, pad=2)
    axis.set_xlabel("Group")
    axis.set_ylabel(value_label)


SWARM_ROWS = 40
"""Value bands the object points of one figure are grouped into for spreading.

Forty bands over the figure's value range is about one band per object
marker's height on the default axis, so points in one band would overlap if
they shared an x position and points in different bands mostly do not."""


def _finite_span(values: Iterable[float]) -> tuple[float, float] | None:
    finite = [value for value in values if math.isfinite(value)]
    return (min(finite), max(finite)) if finite else None


OBJECT_MARKER_AREA = 28.0
"""Area, in points squared, of an object point when its group's swarm is sparse."""

SMALLEST_OBJECT_MARKER_DIAMETER = 2.2
"""The smallest object point drawn, in points; a smaller dot is lost on screen and in print."""

SWARM_WIDTH_POINTS = 36.0
"""The width a group's swarm takes on the figure's default panel, in points.

A panel 4.6 in wide with three groups gives each group about 60 points of
axis, of which the swarm's ±0.3 of the group's slot is about 36. Object
points are sized so the most crowded band's points sit side by side in that
width without covering one another, until they reach the smallest size."""


@dataclass(frozen=True)
class _Swarm:
    offsets: list[float]
    crowded: int
    """How many points the group's most crowded value band holds."""


def _object_marker_size(crowded: int) -> float:
    """The area of every object point in a figure whose most crowded band holds ``crowded`` points.

    One size for the whole figure, so groups are drawn alike; it shrinks as
    the crowding grows, so the replicates in a crowded band stay visible
    beside each other rather than the last replicate drawn covering the rest.
    """

    if crowded <= 1 or SWARM_WIDTH_POINTS / crowded >= math.sqrt(OBJECT_MARKER_AREA):
        return OBJECT_MARKER_AREA
    diameter = max(SMALLEST_OBJECT_MARKER_DIAMETER, SWARM_WIDTH_POINTS / crowded)
    return diameter * diameter


def _swarm_offsets(
    values: Sequence[float],
    span: tuple[float, float] | None,
    *,
    half_width: float,
) -> _Swarm:
    """Sideways offsets that lay one group's points out as a beeswarm.

    Points are grouped into ``SWARM_ROWS`` bands of value over ``span``, the
    whole figure's range, so a band is the same height in every group.
    Within a group every point sits the same step from its neighbour in its
    band, and the step is set so the group's most crowded band fills
    ``±half_width``: a band's width is proportional to how many points it
    holds, which draws the group's distribution the way a violin outline
    would, and a lone point stays on the centre line. Inside a band the
    lowest value takes the centre and the rest alternate outward, ties going
    by row order, so the layout is the same on every draw. Only the x
    position is chosen; every point stays at its measured value.
    """

    if span is None:
        return _Swarm([0.0] * len(values), 0)
    low, high = span
    band_height = (high - low) / SWARM_ROWS
    bands: dict[int, list[int]] = defaultdict(list)
    for index, value in enumerate(values):
        if not math.isfinite(value):
            continue
        band = 0 if band_height == 0.0 else min(int((value - low) / band_height), SWARM_ROWS - 1)
        bands[band].append(index)
    offsets = [0.0] * len(values)
    crowded = max((len(members) for members in bands.values()), default=0)
    if crowded <= 1:
        return _Swarm(offsets, crowded)
    step = 2.0 * half_width / (crowded - 1)
    for members in bands.values():
        members.sort(key=lambda index: (values[index], index))
        count = len(members)
        slots = sorted(
            ((slot - (count - 1) / 2.0) * step for slot in range(count)),
            key=lambda x: (abs(x), x),
        )
        for index, x in zip(members, slots, strict=True):
            offsets[index] = x
    return _Swarm(offsets, crowded)


def _offset(index: int, count: int, *, scale: float) -> float:
    if count <= 1:
        return 0.0
    return ((index / (count - 1)) - 0.5) * scale


__all__ = [
    "CLIPPED_LEGEND_LABELS",
    "CLIPPED_POINT_GIDS",
    "OBJECT_POINT_GID",
    "REPLICATE_LINK_GID",
    "DistributionFigure",
    "DistributionRow",
    "DistributionTable",
    "build_distribution_table",
    "render_superplot_figure",
]
