"""Human-readable summaries of comparison outcomes.

Method labels, result sentences, group tables and denominator lines are
built here from a :class:`~.engine.MeasurementOutcome`; they state only what
the engine computed and never imply a test that was not run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ciliascope.analysis.inference_units import INFERENCE_UNITS
from ciliascope.analysis.specification import (
    MEDIAN_REDUCER_ID,
    canonical_endpoint_contract,
    is_canonical_endpoint,
)

from .project import ASSUMED_REPLICATE_LABEL

if TYPE_CHECKING:
    from .engine import ContrastOutcome, GroupSummary, MeasurementOutcome

DESCRIPTIVE_METHOD_LABEL = "Replicate means; not tested"

# What a result sentence calls each of a cilium's two lengths. A replicate
# counts toward either only if it measured a cilium, which the sentence says.
_LENGTH_NAMES = {
    "tip_to_tip_length_um": "cilium length",
    "length_um": "centerline length",
}


def replicate_value_word(endpoint_id: str, inferential: bool = True) -> str:
    """Name the replicate summary statistic in the plural.

    Parameters
    ----------
    endpoint_id : str
        Endpoint being reported.
    inferential : bool
        Whether the measurement family supports inference.

    Returns
    -------
    str
        ``medians`` for inferential canonical endpoints using the median
        reducer, including detector-unit intensities. Otherwise ``means``.
    """

    if (
        inferential
        and is_canonical_endpoint(endpoint_id)
        and canonical_endpoint_contract(endpoint_id)[0] == MEDIAN_REDUCER_ID
    ):
        return "medians"
    return "means"


def descriptive_method_label(replicate_values: str = "means") -> str:
    """Label a summary that has no inferential test.

    Parameters
    ----------
    replicate_values : str
        Plural name of the replicate summary.

    Returns
    -------
    str
        Replicate statistic and an indication that no test ran.
    """

    return f"Replicate {replicate_values}; not tested"


BLOCK_F_ASSUMPTION = (
    "The randomized-block F assumes the groups differ by the same amount, up to "
    "noise, in every experiment (sphericity). With this few experiments that cannot "
    "be checked, so no correction is applied; the paired contrasts do not rely on it."
)
"""What the block F beside matched contrasts assumes, stated wherever it is reported."""


def method_label(
    outcome_or_group_count: int,
    *,
    replicates_matched: bool = False,
    contrasts: bool = True,
    replicate_values: str = "means",
) -> str:
    """Name the replicate-level inferential route for a group count and design.

    Parameters
    ----------
    outcome_or_group_count : int
        The number of groups compared.
    replicates_matched : bool, optional
        Whether replicates are matched across groups.
    contrasts : bool, optional
        False when no reference group was chosen, so three or more groups
        get only the omnibus test and the label names only that.
    replicate_values : str, optional
        What each replicate's value is, as :func:`replicate_value_word`
        gives it.

    Returns
    -------
    str
        Two groups: Welch's t, or paired t when matched. Three or more with
        contrasts: Welch's t, or paired t with the randomized-block F when
        matched, Bonferroni-corrected across groups. Three or more without
        contrasts: Welch's one-way ANOVA, or the randomized-block F when
        matched.

    Raises
    ------
    ValueError
        When fewer than two groups are given.
    """

    if outcome_or_group_count < 2:
        raise ValueError("at least two groups are required")
    values = f"replicate {replicate_values}"
    if outcome_or_group_count > 2 and not contrasts:
        if replicates_matched:
            return f"Randomized-block F on matched {values}"
        return f"Welch's one-way ANOVA on {values}"
    if replicates_matched:
        if outcome_or_group_count == 2:
            return f"Paired t on matched {values}"
        return (
            f"Paired t on matched {values}, Bonferroni-corrected across groups; "
            "randomized-block F"
        )
    if outcome_or_group_count == 2:
        return f"Welch's t on {values}"
    return f"Welch's t on {values}, Bonferroni-corrected across groups"


def _replicate_values(outcome: MeasurementOutcome) -> str:
    return replicate_value_word(outcome.family.endpoint_id, outcome.family.inferential)


def _family_size(outcome: MeasurementOutcome) -> int:
    """The number of reference-versus-each contrasts sharing one Bonferroni family."""

    return len(outcome.contrasts) if len(outcome.groups) > 2 else 1


def _interval_label(outcome: MeasurementOutcome) -> str:
    """What a contrast's interval is: marginal for one contrast, simultaneous for a family."""

    m = _family_size(outcome)
    return "95% CI" if m == 1 else f"95% simultaneous CI (Bonferroni, m={m})"


def _interval_header(outcome: MeasurementOutcome) -> str:
    m = _family_size(outcome)
    return "95% CI" if m == 1 else f"95% simultaneous CI, Bonferroni m={m}"


def _number(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.4g}"


def _table_value(value: float | None, unit_symbol: str | None, *, is_percent: bool) -> str:
    """A measurement value at the precision its unit supports, for a column of them.

    Percentages carry one decimal, micrometre quantities two, everything else
    three significant figures; a column keeps one convention so it can be
    read down at a glance. Three figures of a value of a thousand or more are
    written out in full (``1580``, not ``1.58e+03``), as detector-unit
    intensities in the thousands are read.
    """

    if value is None:
        return "unavailable"
    if is_percent:
        text = f"{value:.1f}"
    elif unit_symbol and "µm" in unit_symbol:
        text = f"{value:.2f}"
    else:
        text = f"{value:.3g}"
        if "e+" in text:
            text = f"{float(text):.0f}"
    # A value that rounds to zero is shown as zero, not as "-0.00".
    return text.lstrip("-") if float(text) == 0 else text


def format_p(p_value: float) -> str:
    """Format a p-value for a comparison report.

    Parameters
    ----------
    p_value : float
        Probability to display.

    Returns
    -------
    str
        Two significant figures, with ``< 0.001`` below 0.001 and
        ``> 0.99`` above 0.99.
    """

    if p_value < 0.001:
        return "< 0.001"
    if p_value > 0.99:
        return "> 0.99"
    return f"{p_value:.2g}"


def result_sentence(outcome: MeasurementOutcome, contrast: ContrastOutcome) -> str:
    """Describe one contrast without implying inference when none was run.

    Parameters
    ----------
    outcome : MeasurementOutcome
        The measurement the contrast belongs to.
    contrast : ContrastOutcome
        One condition against the reference.

    Returns
    -------
    str
        For a contrast that was not tested, the reason no test ran.
        Otherwise the two group means, the estimate (a difference, in
        percentage points for ``percent_ciliated``, or a condition-over-
        reference fold change for a ratio family) with its interval, the
        test, and the p-value: Bonferroni-adjusted when more than two groups
        share the family, raw otherwise. With matched replicates the means
        and estimate are over the matched experiments only, and each
        replicate held by one group only is named after the result.
    """

    if contrast.status != "inferential":
        reason = contrast.detail or contrast.reason_code or outcome.reason or "no approved test"
        return f"No hypothesis test was run: {reason.rstrip('.')}."
    if contrast.design == "matched_replicates":
        return _matched_sentence(outcome, contrast)
    groups = {group.group: group for group in outcome.groups}
    condition_mean = groups[contrast.condition].mean
    reference_mean = groups[contrast.reference].mean
    low, high = contrast.interval or (None, None)
    if outcome.family.endpoint_id == "percent_ciliated":
        # A group mean is a percentage; the difference between two percentages
        # is in percentage points.
        mean_suffix, difference_suffix = "%", " percentage points"
    else:
        unit = outcome.unit_symbol or ""
        mean_suffix = difference_suffix = f" {unit}" if unit else ""
    if len(outcome.groups) > 2 and contrast.adjusted_p_value is not None:
        # Planned contrasts against a reference share one Bonferroni family;
        # the headline is the adjusted value the method label promises.
        p_text = f"Bonferroni-adjusted p={_number(contrast.adjusted_p_value)}"
    else:
        p_text = f"p={_number(contrast.p_value)}"
    if outcome.contrast_scale_label == "fold change":
        # The replicate values are geometric means and the contrast is a
        # ratio of them, so the sentence says what was divided by what.
        return (
            f"The geometric mean {outcome.value_label} was {_number(condition_mean)} in "
            f"{contrast.condition} and {_number(reference_mean)} in {contrast.reference}, "
            f"a condition-over-reference fold change of {_number(contrast.estimate)} "
            f"({_interval_label(outcome)} {_number(low)} to {_number(high)}; Welch test on replicate log means, "
            f"{p_text})."
        )
    values = _replicate_values(outcome)
    length_name = _LENGTH_NAMES.get(outcome.family.endpoint_id)
    if length_name is not None:
        opening = (
            "Among replicates with at least one measured cilium, "
            f"the mean within-replicate {length_name} was"
        )
    elif values == "medians":
        # Each replicate's value is the median over its cilia; the group's is
        # the mean of those medians.
        opening = f"The mean of the replicate medians of {outcome.value_label} was"
    else:
        opening = f"The mean {outcome.value_label} was"
    return (
        f"{opening} {_number(condition_mean)}{mean_suffix} in {contrast.condition} and "
        f"{_number(reference_mean)}{mean_suffix} in {contrast.reference}, "
        f"a condition-minus-reference difference of {_number(contrast.estimate)}"
        f"{difference_suffix} ({_interval_label(outcome)} {_number(low)} to {_number(high)}{difference_suffix}; "
        f"Welch test on replicate {values}, {p_text})."
    )


def _matched_sentence(outcome: MeasurementOutcome, contrast: ContrastOutcome) -> str:
    """One paired contrast: the per-experiment difference, its interval and test.

    The means named are over the matched experiments only, so the difference
    is theirs; a replicate held by one group only is named after the result.
    """

    n = len(contrast.matched_replicates)
    low, high = contrast.interval or (None, None)
    if len(outcome.groups) > 2 and contrast.adjusted_p_value is not None:
        p_text = f"Bonferroni-adjusted p={_number(contrast.adjusted_p_value)}"
    else:
        p_text = f"p={_number(contrast.p_value)}"
    df = n - 1
    if outcome.contrast_scale_label == "fold change":
        sentence = (
            f"Across {n} experiments, the geometric mean {outcome.value_label} was "
            f"{_number(contrast.condition_mean)} in {contrast.condition} and "
            # exp of the mean log difference is the geometric mean of the
            # experiments' fold changes, not their arithmetic mean.
            f"{_number(contrast.reference_mean)} in {contrast.reference}; the geometric "
            f"mean of the per-experiment fold changes ({contrast.condition} over "
            f"{contrast.reference}) was "
            f"{_number(contrast.estimate)} ({_interval_label(outcome)} {_number(low)} to {_number(high)}; "
            f"paired t on replicate log means, df {df}, {p_text})."
        )
    else:
        if outcome.family.endpoint_id == "percent_ciliated":
            mean_suffix, difference_suffix = "%", " percentage points"
        else:
            unit = outcome.unit_symbol or ""
            mean_suffix = difference_suffix = f" {unit}" if unit else ""
        # A median family names what was paired; the means are the default.
        paired = (
            "paired t on replicate medians"
            if _replicate_values(outcome) == "medians"
            else "paired t"
        )
        # A length replicate counts only if it measured a cilium, as the
        # independent sentence says.
        length_name = _LENGTH_NAMES.get(outcome.family.endpoint_id)
        if length_name is not None:
            opening = (
                f"Among replicates with at least one measured cilium, across {n} experiments "
                f"the mean within-replicate {length_name} was"
            )
        elif _replicate_values(outcome) == "medians":
            opening = (
                f"Across {n} experiments, the mean of the replicate medians of "
                f"{outcome.value_label} was"
            )
        else:
            opening = f"Across {n} experiments, the mean {outcome.value_label} was"
        sentence = (
            f"{opening} "
            f"{_number(contrast.condition_mean)}{mean_suffix} in {contrast.condition} and "
            f"{_number(contrast.reference_mean)}{mean_suffix} in {contrast.reference}; the "
            f"mean per-experiment difference ({contrast.condition} minus {contrast.reference}) "
            f"was {_number(contrast.estimate)}{difference_suffix} ({_interval_label(outcome)} {_number(low)} to "
            f"{_number(high)}{difference_suffix}; {paired}, df {df}, {p_text})."
        )
    for label, group in contrast.unmatched_replicates:
        sentence += (
            f" Replicate {label} has a value only in {group} and is not in this contrast."
        )
    return sentence


def significance_stars(p_value: float | None) -> str:
    """Map a reported p-value to its significance stars.

    Parameters
    ----------
    p_value : float | None
        Probability to display, when a test ran.

    Returns
    -------
    str
        Four, three, two or one stars below 0.0001, 0.001, 0.01 or 0.05,
        respectively. Empty for None or a nonsignificant result.
    """

    if p_value is None:
        return ""
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def headline_p_value(outcome: MeasurementOutcome, contrast: ContrastOutcome) -> float | None:
    """Select the p-value shown beside a contrast.

    Parameters
    ----------
    outcome : MeasurementOutcome
        Measurement and group summaries.
    contrast : ContrastOutcome
        Comparison of one condition with its reference.

    Returns
    -------
    float | None
        Adjusted p-value for more than two groups when available, raw
        p-value otherwise. None when the contrast was not tested.
    """

    if contrast.status != "inferential":
        return None
    if len(outcome.groups) > 2 and contrast.adjusted_p_value is not None:
        return contrast.adjusted_p_value
    return contrast.p_value


def _censored_cilia(outcome: MeasurementOutcome, groups) -> int:
    """Cilia of ``groups`` whose true value clipping leaves open on some side."""

    return sum(
        group.censored_cilia or 0 for group in outcome.groups if group.group in set(groups)
    )


def _difference_unit(outcome: MeasurementOutcome) -> str:
    unit = outcome.unit_symbol or ""
    return f" {unit}" if unit else ""


def clipping_bounds_sentence(outcome: MeasurementOutcome, contrast: ContrastOutcome) -> str | None:
    """Describe the effect of clipping on a recorded difference.

    Parameters
    ----------
    outcome : MeasurementOutcome
        Measurement and group summaries.
    contrast : ContrastOutcome
        Comparison of one condition with its reference.

    Returns
    -------
    str | None
        Possible difference without clipping, using the group table's
        units and precision and spelling out unbounded sides. This range
        describes censoring uncertainty separately from confidence limits.
        None without an estimate, both bounds and a censored cilium in
        at least one of the two groups.
    """

    low, high = contrast.clipping_bound_low, contrast.clipping_bound_high
    if low is None or high is None or contrast.estimate is None:
        return None
    if not _censored_cilia(outcome, (contrast.reference, contrast.condition)):
        return None
    unit = _difference_unit(outcome)

    def fmt(value: float) -> str:
        return _table_value(value, outcome.unit_symbol, is_percent=False)

    name = f"the {contrast.condition} minus {contrast.reference} difference"
    if low == high:
        return f"Clipping cannot move {name} from {fmt(contrast.estimate)}{unit}."
    if math.isinf(low) and math.isinf(high):
        reach = "anywhere, with no lower or upper limit"
    elif math.isinf(high):
        reach = f"anywhere from {fmt(low)}{unit} upward, with no upper limit"
    elif math.isinf(low):
        reach = f"anywhere up to {fmt(high)}{unit}, with no lower limit"
    else:
        reach = f"anywhere from {fmt(low)} to {fmt(high)}{unit}"
    return (
        f"Clipping could move {name} {reach}. This is how far the clipped cilia "
        "could move it, not a confidence interval."
    )


def group_clipping_sentence(outcome: MeasurementOutcome, group: GroupSummary) -> str | None:
    """Describe the effect of clipping on one group's mean of replicate medians.

    Parameters
    ----------
    outcome : MeasurementOutcome
        Measurement and group summaries.
    group : GroupSummary
        Group counts and replicate assignments.

    Returns
    -------
    str | None
        Range in the group's table units and precision, as in
        :func:`clipping_bounds_sentence`. None if the mean or a bound
        is missing or the group has no censored cilia.
    """

    low, high = group.clipping_bound_low, group.clipping_bound_high
    if low is None or high is None or group.mean is None or not group.censored_cilia:
        return None
    unit = _difference_unit(outcome)

    def fmt(value: float) -> str:
        return _table_value(value, outcome.unit_symbol, is_percent=False)

    name = f"the {group.group} mean of replicate medians"
    if low == high:
        return f"Clipping cannot move {name} from {fmt(group.mean)}{unit}."
    if math.isinf(low) and math.isinf(high):
        reach = "anywhere, with no lower or upper limit"
    elif math.isinf(high):
        reach = f"anywhere from {fmt(low)}{unit} upward, with no upper limit"
    elif math.isinf(low):
        reach = f"anywhere up to {fmt(high)}{unit}, with no lower limit"
    else:
        reach = f"anywhere from {fmt(low)} to {fmt(high)}{unit}"
    return (
        f"Clipping could move {name} {reach}. This is how far the clipped cilia "
        "could move it, not a confidence interval."
    )


def group_table(outcome: MeasurementOutcome) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Tabulate the counts, mean and contrast against the reference for each group.

    Parameters
    ----------
    outcome : MeasurementOutcome
        Measurement results for the comparison.

    Returns
    -------
    headers : tuple of str
    rows : tuple of tuple of str
        One row of text cells per group: the group, n at every level, the
        mean in the measurement's unit (geometric mean for a ratio family,
        mean of replicate medians for a median family), and for every
        non-reference group the difference from (or fold change over) the
        reference with its interval and the headline p-value
        (:func:`headline_p_value`) with its stars. A clipped-object column
        appears only when clipping touched some cilium of the comparison;
        with matched replicates a column gives the two matched means each
        contrast compares. Sentences go in the exported results, not in this
        table.
    """

    noun = outcome.object_noun
    is_percent = outcome.family.endpoint_id == "percent_ciliated"
    is_fold_change = outcome.contrast_scale_label == "fold change"
    unit = "%" if is_percent else (f" {outcome.unit_symbol}" if outcome.unit_symbol else "")
    difference_unit = " points" if is_percent else unit
    reference = outcome.contrasts[0].reference if outcome.contrasts else None
    by_condition = {contrast.condition: contrast for contrast in outcome.contrasts}
    # A ratio family shows geometric means, and its contrast is a ratio of
    # them rather than a difference; the headers say which.
    mean_header = "Geometric mean" if is_fold_change else "Mean"
    if _replicate_values(outcome) == "medians":
        # Each replicate's value is its median over cilia, and the group's
        # the mean of those medians.
        mean_header = "Mean of medians"
    # With replicates matched, a contrast is taken over the experiments both
    # groups ran, so the means it subtracts are over those alone; each row
    # shows them beside the group's mean over all its replicates, so the
    # difference reads as the subtraction it is.
    matched = reference is not None and outcome.design == "matched_replicates"
    if matched:
        mean_header += ", all replicates"
    # The share of each group's cilia whose true value clipping leaves open,
    # shown only when clipping touched some cilium of the comparison.
    clipped = any(group.censored_cilia for group in outcome.groups)
    headers = ("Group", "Replicates", "Images", noun.capitalize())
    if clipped:
        headers += (f"Clipped {noun}",)
    headers += (mean_header,)
    if matched:
        headers += (
            f"Matched geometric means vs {reference}"
            if is_fold_change
            else f"Matched means vs {reference}",
        )
    if reference is not None:
        p_header = "p (Bonferroni)" if len(outcome.groups) > 2 else "p"
        contrast_header = (
            f"Fold change over {reference} ({_interval_header(outcome)})"
            if is_fold_change
            else f"Difference from {reference} ({_interval_header(outcome)})"
        )
        headers += (contrast_header, p_header)
    rows = []

    def fmt(value: float | None) -> str:
        return _table_value(value, outcome.unit_symbol, is_percent=is_percent)

    for group in outcome.groups:
        mean = "unavailable" if group.mean is None else f"{fmt(group.mean)}{unit}"
        row = [
            group.group,
            _replicate_cell(group),
            str(group.image_count),
            str(group.object_count),
        ]
        if clipped:
            row.append(
                ""
                if group.censored_cilia is None
                else f"{group.censored_cilia} of {group.object_count}"
            )
        row.append(mean)
        if matched:
            row.append(_matched_means_cell(by_condition.get(group.group), fmt, unit, is_fold_change))
        if reference is not None:
            if group.group == reference:
                row += ["reference", ""]
            else:
                contrast = by_condition.get(group.group)
                if contrast is None or contrast.estimate is None:
                    row += ["unavailable", ""]
                else:
                    low, high = contrast.interval or (None, None)
                    interval = f" ({fmt(low)} to {fmt(high)})" if contrast.interval else ""
                    p_value = headline_p_value(outcome, contrast)
                    p_cell = (
                        "no test"
                        if p_value is None
                        else f"{format_p(p_value)} {significance_stars(p_value)}".rstrip()
                    )
                    row += [f"{fmt(contrast.estimate)}{difference_unit}{interval}", p_cell]
        rows.append(tuple(row))
    return headers, tuple(rows)


def _matched_means_cell(contrast, fmt, unit: str, is_fold_change: bool) -> str:
    """``7.03 − 5.30 µm (n=3)``: the two means the contrast compares; empty for the reference."""

    if contrast is None:
        return ""
    if contrast.condition_mean is None or contrast.reference_mean is None:
        return "no matched replicate"
    operator = "/" if is_fold_change else "−"
    return (
        f"{fmt(contrast.condition_mean)} {operator} {fmt(contrast.reference_mean)}{unit} "
        f"(n={len(contrast.matched_replicates)})"
    )


def _replicate_cell(group: GroupSummary) -> str:
    """The replicate count as the group table shows it, an assumed replicate named."""

    if group.assumed_replicate == "sole":
        if group.replicate_count == 0:
            return "no usable replicate (assumed)"
        return f"{group.replicate_count} (assumed)"
    if group.assumed_replicate == "beside_declared":
        return f"{group.replicate_count} + 1 assumed, not counted"
    return str(group.replicate_count)


def assumed_replicate_note(group: GroupSummary) -> str:
    """Explain the contribution of an assumed replicate to the exported summary.

    Parameters
    ----------
    group : GroupSummary
        Group counts and replicate assignments.

    Returns
    -------
    str
        Summary only for a sole assumed replicate. When declared replicates
        exist, the note explains the exclusion of the assumed replicate
        from counts, mean and test. Empty if none was assumed.
    """

    if group.assumed_replicate == "sole":
        return (
            f"Only Replicate {ASSUMED_REPLICATE_LABEL}: no Replicate was declared, "
            "so the group is summarized and not tested."
        )
    if group.assumed_replicate == "beside_declared":
        return (
            f"Images with no declared Replicate are listed as Replicate "
            f"{ASSUMED_REPLICATE_LABEL} and left out of this group's counts, mean and test."
        )
    return ""


def n_line(group: GroupSummary, object_noun: str = "cilia") -> str:
    """Report replicate, image and object denominators for one group.

    Parameters
    ----------
    group : GroupSummary
        Group counts and replicate assignments.
    object_noun : str
        Plural name of the objects counted.

    Returns
    -------
    str
        The sole replicate is marked if assumed. When declared replicates
        exist, only their counts are used and the assumed replicate is
        listed separately. The number of excluded objects follows if nonzero.
    """

    object_one = _SINGULAR.get(object_noun, object_noun)
    replicates = f"n = {_counted(group.replicate_count, 'replicate', 'replicates')}"
    if group.assumed_replicate == "sole":
        replicates = (
            "no usable replicate (assumed)"
            if group.replicate_count == 0
            else f"{replicates} (assumed)"
        )
    line = (
        f"{replicates} · "
        f"{_counted(group.image_count, 'image', 'images')} · "
        f"{_counted(group.object_count, object_one, object_noun)}"
    )
    if group.assumed_replicate == "beside_declared":
        line += f"; Replicate {ASSUMED_REPLICATE_LABEL} shown, not counted"
    if group.excluded_object_count:
        line += (
            f"; {_counted(group.excluded_object_count, object_one, object_noun)} "
            "excluded by the measurement"
        )
    return line


# The singular of each plural noun the declared units of inference name
# their objects by.
_SINGULAR = {unit.plural_noun: unit.singular_noun for unit in INFERENCE_UNITS}


def _counted(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def profile_n_line(group: GroupSummary) -> str:
    """Report the wells and cilia behind a condition's mean profile.

    Parameters
    ----------
    group : GroupSummary
        Group counts and replicate assignments.

    Returns
    -------
    str
        Counts with assumed wells and excluded cilia identified as in
        :func:`n_line`.
    """

    cilia = _counted(group.object_count, "cilium", "cilia")
    wells = f"n = {_counted(group.replicate_count, 'well', 'wells')}"
    if group.assumed_replicate == "sole":
        wells = "no usable well (assumed)" if group.replicate_count == 0 else f"{wells} (assumed)"
    line = f"{wells} · {cilia}"
    if group.assumed_replicate == "beside_declared":
        line += f"; Replicate {ASSUMED_REPLICATE_LABEL} shown, not counted"
    if group.excluded_object_count:
        line += (
            f"; {_counted(group.excluded_object_count, 'cilium', 'cilia')} "
            "excluded by the measurement"
        )
    return line


def binned_n_line(group: GroupSummary) -> str:
    """Report sample sizes and clipping for a binned profile.

    Parameters
    ----------
    group : GroupSummary
        Group counts and replicate assignments.

    Returns
    -------
    str
        :func:`profile_n_line` plus the share of cilia with clipping or
        indeterminate clipping in the grown region when the count is nonzero.
    """

    line = profile_n_line(group)
    if group.censored_cilia:
        line += (
            f"; {group.censored_cilia} of {_counted(group.object_count, 'cilium', 'cilia')} "
            "clipped in the grown region or not judged"
        )
    return line


__all__ = [
    "BLOCK_F_ASSUMPTION",
    "DESCRIPTIVE_METHOD_LABEL",
    "binned_n_line",
    "clipping_bounds_sentence",
    "group_clipping_sentence",
    "descriptive_method_label",
    "format_p",
    "group_table",
    "headline_p_value",
    "method_label",
    "assumed_replicate_note",
    "n_line",
    "profile_n_line",
    "replicate_value_word",
    "result_sentence",
    "significance_stars",
]
