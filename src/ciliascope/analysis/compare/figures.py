"""SuperPlot and profile figures for completed comparisons."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ciliascope.analysis.plots.distribution import render_superplot_figure
from ciliascope.analysis.plots.style import OKABE_ITO_COLORS, apply_ciliascope_style

from .cohort_bridge import cohort_sample_id
from .engine import BinnedProfileOutcome, CompareRun, MeasurementOutcome, ProfileOutcome
from .families import binned_value_label
from .readout import (
    binned_n_line,
    headline_p_value,
    n_line,
    profile_n_line,
    replicate_value_word,
    significance_stars,
)

_OBJECT_ID_COLUMNS = {
    "per_cilium": "cilium_id",
    "per_nucleus": "nucleus_id",
    "per_field_summary": "field_id",
}
_RATE_ENDPOINTS = frozenset({"percent_ciliated", "cilia_per_100_nuclei"})


def superplot_for_outcome(
    outcome: MeasurementOutcome,
    *,
    axis: Axes | None = None,
    caption: bool = True,
    title: bool = True,
) -> Figure:
    """Render object observations and randomized-unit values for one outcome.

    Parameters
    ----------
    outcome : MeasurementOutcome
        A scalar measurement whose source table is ``per_cilium``,
        ``per_nucleus`` or ``per_field_summary``.
    axis : Axes or None, optional
        The axes to draw on; a new figure is made when ``None``.
    caption : bool, optional
        Whether to write each group's denominators, the pairing sentence
        (:func:`linking_caption`) and any not-tested sentence beneath.
    title : bool, optional
        Whether to title the axes with the measurement's label.

    Returns
    -------
    Figure
        A SuperPlot: every object, each replicate's reported value, the
        group values, and a starred bracket from the reference to each group
        whose headline p-value is below 0.05.

    Raises
    ------
    KeyError
        When the outcome's source table is not one of those three.
    """

    object_id_column = _OBJECT_ID_COLUMNS[outcome.family.source_table_role]
    rows = [
        {
            "condition": item.group,
            "biological_replicate_id": item.replicate,
            # The image is its run and its name together: two runs may
            # each hold an image of the same name.
            "sample_id": cohort_sample_id(item.run_id, item.sample_id),
            object_id_column: item.object_id,
            "value": item.value,
        }
        for item in outcome.objects
    ]
    # The replicate markers are the values the comparison reported for each
    # replicate, never a mean re-derived from the drawn objects: those are the
    # numbers the test ran on. For most endpoints that value is the mean of the
    # replicate's admitted objects; a rate's is a pooled ratio of counts, a
    # log-scale family's a geometric mean and a detector-unit intensity's the
    # median, so the legend says which.
    replicate_values = {(item.group, item.replicate): item.value for item in outcome.units}
    replicate_label = (
        "Replicate median"
        if replicate_value_word(outcome.family.endpoint_id, outcome.family.inferential)
        == "medians"
        else "Replicate mean"
    )
    # A cilium whose true value clipping leaves open is drawn at its recorded
    # value with an arrow towards where the true value can lie.
    clipped_objects = {
        (cohort_sample_id(item.run_id, item.sample_id), item.object_id): (
            item.clipping.right,
            item.clipping.left,
        )
        for item in outcome.objects
        if item.clipping is not None and (item.clipping.right or item.clipping.left)
    }
    condition_values = None
    if any(unit.assumed for unit in outcome.units):
        # An assumed replicate beside declared ones is drawn but not counted,
        # so the bar is the group mean the comparison reported, not the mean
        # of every marker drawn.
        condition_values = {
            group.group: group.mean for group in outcome.groups if group.mean is not None
        }
    if outcome.family.endpoint_id in _RATE_ENDPOINTS:
        replicate_label = "Replicate rate"
    elif outcome.contrast_scale_label == "fold change":
        replicate_label = "Replicate geometric mean"
        # The bar is the group's geometric mean over replicates, which is not
        # the arithmetic mean of the replicate geometric means.
        condition_values = {
            group.group: group.mean for group in outcome.groups if group.mean is not None
        }
    matched = outcome.design == "matched_replicates"
    # Colour says which replicates are one experiment. With replicates
    # matched, a declared label is one experiment in every group and keeps
    # its colour across them, and the labels the statistics pair are joined.
    # Otherwise each group's replicates are its own, so no colour suggests a
    # link the test does not use. An assumed replicate is never declared and
    # is never shared.
    shared = (
        frozenset(unit.replicate for unit in outcome.units if not unit.assumed)
        if matched
        else frozenset()
    )
    result = render_superplot_figure(
        rows,
        value_key="value",
        value_label=outcome.value_label,
        condition_order=tuple(group.group for group in outcome.groups),
        object_id_column=object_id_column,
        replicate_values=replicate_values,
        replicate_label=replicate_label,
        condition_values=condition_values,
        axis=axis,
        shared_replicates=shared,
        linked_replicates=outcome.paired_replicates if matched else frozenset(),
        clipped_objects=clipped_objects,
    )
    plot_axis = result.axes["superplot"]
    plot_axis.set_title(outcome.value_label if title else "")
    _add_significance_brackets(plot_axis, outcome)
    if caption:
        lines = [
            f"{group.group}: {n_line(group, outcome.object_noun)}" for group in outcome.groups
        ]
        linking = linking_caption(outcome)
        if linking is not None:
            lines.append(linking)
        if outcome.not_tested_sentence:
            lines.append(outcome.not_tested_sentence)
        plot_axis.text(
            0.5, -0.25, "\n".join(lines), transform=plot_axis.transAxes, ha="center", va="top"
        )
    return result.figure


def linking_caption(outcome: MeasurementOutcome) -> str | None:
    """Describe the experiment links and the matched test in a figure.

    Parameters
    ----------
    outcome : MeasurementOutcome
        Result represented by the figure.

    Returns
    -------
    str | None
        Caption with matched pair counts, the block F sample size or a
        statement that no paired test ran. None for unpaired designs.
    """

    if outcome.design != "matched_replicates":
        return None
    counts = sorted(
        {
            len(contrast.matched_replicates)
            for contrast in outcome.contrasts
            if contrast.status == "inferential"
        }
    )
    if not counts:
        omnibus = outcome.omnibus
        if omnibus is not None and omnibus.status == "inferential":
            return (
                "Lines join replicates from the same experiment; randomized-block F on "
                f"{len(omnibus.replicates_used)} replicates."
            )
        return "Lines join replicates from the same experiment; no paired test ran."
    n = str(counts[0]) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"
    values = replicate_value_word(outcome.family.endpoint_id, outcome.family.inferential)
    return (
        "Lines join replicates from the same experiment; "
        f"paired t on {n} matched replicate {values}."
    )


def profile_figure_for_outcome(
    outcome: ProfileOutcome,
    *,
    axis: Axes | None = None,
    caption: bool = True,
    title: bool = True,
) -> Figure:
    """One thin line per well, the condition mean bold, a band across wells.

    Parameters
    ----------
    outcome : ProfileOutcome
        One marker's reduced intensity profile.
    axis : Axes or None, optional
        The axes to draw on; a new single-column figure is made when
        ``None``.
    caption : bool, optional
        Whether to write each group's wells and cilia, and any not-tested
        sentence, beneath.
    title : bool, optional
        Whether to title the axes with the family's label.

    Returns
    -------
    Figure
        Intensity (AU) against fractional arclength from base to tip. The
        band is the t-interval across wells and is drawn only where a
        condition has at least two; a one-well condition shows its mean
        alone and the caption says it was not tested. An assumed or
        uncounted well is dashed. A group keeps its colour whatever the
        group order.
    """

    if axis is None:
        apply_ciliascope_style(column_width="single", aspect_ratio=0.78)
        figure = Figure(constrained_layout=True)
        axis = figure.add_subplot()
    else:
        figure = axis.figure
    reduction = outcome.reduction
    # Drawn and listed in the comparison's group order; each group's colour
    # goes by its name, so reordering the groups does not recolour them.
    groups = list(reduction.conditions)
    colours = {
        group: OKABE_ITO_COLORS[index % len(OKABE_ITO_COLORS)]
        for index, group in enumerate(
            sorted({*groups, *(well.group for well in reduction.wells.values())})
        )
    }
    # The house style puts a marker on every point; fifty points per curve
    # would bury the lines, so these are drawn plain. An assumed well is
    # dashed, whether it is its group's only well or is shown beside
    # declared ones and left out of the condition's mean and band.
    for well in reduction.wells.values():
        axis.plot(
            reduction.grid,
            well.mean,
            color=colours[well.group],
            linewidth=0.8,
            alpha=0.5,
            linestyle="--" if well.assumed or not well.counted else "-",
            marker="none",
        )
    for group in groups:
        condition = reduction.conditions[group]
        axis.plot(
            reduction.grid,
            condition.mean,
            color=colours[group],
            linewidth=2.0,
            label=group,
            marker="none",
        )
        if condition.ci_low is not None and condition.ci_high is not None:
            axis.fill_between(
                reduction.grid,
                condition.ci_low,
                condition.ci_high,
                color=colours[group],
                alpha=0.2,
                linewidth=0,
            )
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Fractional arclength, base to tip")
    axis.set_ylabel("Intensity (AU)")
    axis.set_title(outcome.family.label if title else "")
    if groups:
        axis.legend(frameon=False)
    if caption:
        lines = [f"{group.group}: {profile_n_line(group)}" for group in outcome.groups]
        if outcome.not_tested_sentence:
            lines.append(outcome.not_tested_sentence)
        axis.text(0.5, -0.25, "\n".join(lines), transform=axis.transAxes, ha="center", va="top")
    return figure


BIN_CILIUM_COUNT_GID = "bin_cilium_count"
"""The gid prefix of a condition's cilia-per-bin line; the condition follows a colon."""
BIN_CLIPPED_COUNT_GID = "bin_clipped_cilium_count"
"""The gid prefix of a condition's clipped-cilia-per-bin line."""


def _bin_steps(
    start_um: np.ndarray, span_um: np.ndarray, *values: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Each bin drawn flat across its span, as x and one y per ``values``.

    A bin with no value (``nan``) is skipped, and the line breaks where the
    next bin drawn does not start where the last one ended.
    """

    x: list[float] = []
    ys: list[list[float]] = [[] for _ in values]
    end = None
    for index, start in enumerate(start_um):
        span = span_um[index]
        if not np.isfinite(span) or not np.isfinite(values[0][index]):
            continue
        if end is not None and not math.isclose(end, start, rel_tol=1e-9, abs_tol=1e-12):
            x.append(math.nan)
            for y in ys:
                y.append(math.nan)
        x.extend((float(start), float(start + span)))
        for y, series in zip(ys, values, strict=True):
            y.extend((float(series[index]), float(series[index])))
        end = float(start + span)
    return (np.array(x), *(np.array(y) for y in ys))


def binned_profile_figure_for_outcome(
    outcome: BinnedProfileOutcome, *, caption: bool = True, title: bool = True
) -> Figure:
    """One bin readout from the base: wells thin, condition means bold, a band across wells.

    Parameters
    ----------
    outcome : BinnedProfileOutcome
        One marker's reduced bin readout.
    caption : bool, optional
        Whether to write each group's wells, cilia and clipped cilia, and
        any not-tested sentence, beneath both axes.
    title : bool, optional
        Whether to title the upper axes with the family's label.

    Returns
    -------
    Figure
        A new figure. Each bin is drawn flat across its span, so a profile
        ends where the longest cilium behind it ends. The band is the
        t-interval across wells, drawn where a bin has at least two. The
        strip beneath counts the cilia behind each condition's bin, solid,
        and how many of those are clipped in the grown region, dotted, so a
        bin few cilia reach, or many clipped ones, is read for what it is.
    """

    apply_ciliascope_style(column_width="double", aspect_ratio=0.6)
    figure = Figure(constrained_layout=True)
    axis, counts = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (3, 1)})
    reduction = outcome.reduction
    groups = list(reduction.conditions)
    colours = {
        group: OKABE_ITO_COLORS[index % len(OKABE_ITO_COLORS)]
        for index, group in enumerate(
            sorted({*groups, *(well.group for well in reduction.wells.values())})
        )
    }
    start = reduction.start_um
    for well in reduction.wells.values():
        x, y = _bin_steps(start, well.span_um, well.value)
        axis.plot(
            x,
            y,
            color=colours[well.group],
            linewidth=0.8,
            alpha=0.5,
            linestyle="--" if well.assumed or not well.counted else "-",
            marker="none",
        )
    right = 0.0
    for group in groups:
        condition = reduction.conditions[group]
        x, mean, low, high = _bin_steps(
            start, condition.span_um, condition.mean, condition.ci_low, condition.ci_high
        )
        axis.plot(x, mean, color=colours[group], linewidth=2.0, label=group, marker="none")
        if np.any(np.isfinite(low)):
            axis.fill_between(x, low, high, color=colours[group], alpha=0.2, linewidth=0)
        present = condition.cilium_count > 0
        x, cilia, clipped = _bin_steps(
            start,
            np.where(present, condition.span_um, np.nan),
            condition.cilium_count.astype(np.float64),
            condition.clipped_cilium_count.astype(np.float64),
        )
        counts.plot(
            x,
            cilia,
            color=colours[group],
            linewidth=1.4,
            marker="none",
            gid=f"{BIN_CILIUM_COUNT_GID}:{group}",
        )
        counts.plot(
            x,
            clipped,
            color=colours[group],
            linewidth=1.2,
            linestyle=":",
            marker="none",
            gid=f"{BIN_CLIPPED_COUNT_GID}:{group}",
        )
        if x.size:
            right = max(right, float(np.nanmax(x)))
    axis.set_xlim(0.0, right if right > 0.0 else 1.0)
    axis.set_ylabel(f"{binned_value_label(outcome.readout_id)} (AU)")
    axis.set_title(outcome.family.label if title else "")
    if groups:
        axis.legend(frameon=False)
    counts.set_ylim(bottom=0.0)
    counts.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    counts.set_ylabel("Cilia")
    counts.set_xlabel("Distance from base (µm)")
    counts.plot([], [], color="0.35", linewidth=1.4, marker="none", label="per bin")
    counts.plot(
        [], [], color="0.35", linewidth=1.2, linestyle=":", marker="none", label="clipped"
    )
    counts.legend(
        frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize="small"
    )
    if caption:
        # Beneath both axes, where the layout leaves it room.
        lines = [f"{group.group}: {binned_n_line(group)}" for group in outcome.groups]
        if outcome.not_tested_sentence:
            lines.append(outcome.not_tested_sentence)
        figure.supxlabel("\n".join(lines), fontsize="small")
    return figure


def _add_significance_brackets(axis: Axes, outcome: MeasurementOutcome) -> None:
    """Draw a starred bracket from the reference to every group that differs from it.

    Only tested contrasts with a headline p-value below 0.05 get a bracket;
    a group with no test or no difference gets nothing, so the absence of a
    bracket is not a claim. Brackets stack upward from the top of the data.
    """

    # Groups sit at the ticks in the order the plot was given them; the tick
    # labels themselves may be wrapped for display, so the lookup goes by
    # position rather than by text.
    positions = {
        group.group: float(tick)
        for tick, group in zip(axis.get_xticks(), outcome.groups, strict=False)
    }
    starred = []
    for contrast in outcome.contrasts:
        stars = significance_stars(headline_p_value(outcome, contrast))
        if stars and contrast.reference in positions and contrast.condition in positions:
            starred.append((contrast, stars))
    if not starred:
        return
    low, high = axis.get_ylim()
    span = high - low
    if span <= 0:
        return
    step = 0.08 * span
    top = high
    for level, (contrast, stars) in enumerate(starred):
        y = high + step * (level + 0.4)
        x0, x1 = sorted((positions[contrast.reference], positions[contrast.condition]))
        tick = 0.02 * span
        axis.plot(
            [x0, x0, x1, x1],
            [y - tick, y, y, y - tick],
            color="black",
            linewidth=0.8,
            marker="none",
        )
        axis.text((x0 + x1) / 2, y, stars, ha="center", va="bottom", fontsize=9)
        top = y + step
    axis.set_ylim(low, top)


def comparison_panel(run: CompareRun, *, columns: int = 3) -> Figure:
    """Render all available inferential and descriptive outcomes in a grid.

    Parameters
    ----------
    run : CompareRun
        The completed comparison; outcomes with any other status are left
        out.
    columns : int, optional
        Panels per row.

    Returns
    -------
    Figure
        One SuperPlot per outcome without captions, a descriptive one
        titled as such; unused grid cells are removed.

    Raises
    ------
    ValueError
        When ``columns`` is below one or no outcome can be plotted.
    """

    if columns < 1:
        raise ValueError("columns must be at least one")
    outcomes = tuple(
        outcome for outcome in run.outcomes if outcome.status in {"inferential", "descriptive_only"}
    )
    if not outcomes:
        raise ValueError("run has no outcomes that can be plotted")
    apply_ciliascope_style(column_width="double")
    rows = math.ceil(len(outcomes) / columns)
    # Each panel gets the room a single figure would: the grid is for reading
    # every measurement side by side, not for fitting them on one screen. The
    # per-group n lines are left to the tables that accompany the export; in
    # a grid they overprint their neighbours.
    figure = Figure(figsize=(4.6 * columns, 4.0 * rows), constrained_layout=True)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    for axis, outcome in zip(axes, outcomes, strict=False):
        superplot_for_outcome(outcome, axis=axis, caption=False)
        title = outcome.value_label
        if outcome.status == "descriptive_only":
            title += " (descriptive only)"
        axis.set_title(title)
    for axis in axes[len(outcomes) :]:
        figure.delaxes(axis)
    return figure


__all__ = [
    "BIN_CILIUM_COUNT_GID",
    "BIN_CLIPPED_COUNT_GID",
    "binned_profile_figure_for_outcome",
    "comparison_panel",
    "profile_figure_for_outcome",
    "superplot_for_outcome",
]
