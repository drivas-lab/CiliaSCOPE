"""Comparisons within experiments that measured multiple groups together.

A shared replicate label identifies an independent experiment, such as
one culture, day or staining batch. Matching accounts for shifts common
to all its groups. A replicate contributes the endpoint's declared
summary, such as a mean, a median, a pooled rate or a mean log ratio.
Clipping bounds describe uncertainty from censored intensities separately
from confidence intervals. An infinite bound withholds a test that uses
that observation.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from ciliascope.analysis.clipping import CLIPPING_UNBOUNDED, is_unbounded, unbounded_detail
from ciliascope.analysis.statistics.bootstrap import paired_difference_t_interval
from ciliascope.analysis.statistics.effect_sizes import hedges_g

BlockValues = Mapping[tuple[str, str], float]
"""Replicate values keyed by (group, replicate label)."""

BlockBounds = Mapping[tuple[str, str], tuple[float, float]]
"""Replicate clipping bounds ``(low, high)`` keyed by (group, replicate label)."""


@dataclass(frozen=True)
class PairedContrastResult:
    """Paired t test of a condition minus the reference.

    Attributes
    ----------
    contrast_id : str
        Name of this condition versus the reference.
    reference, condition : str
        Groups compared, with the reference subtracted from the condition.
    matched_replicates : tuple[str, ...]
        Shared labels in reference order.
    unmatched_replicates : tuple[tuple[str, str], ...]
        Each unpaired label and the group in which it occurs.
    reference_mean, condition_mean : float
        Means over matched replicates only.
    estimate : float
        Mean of the paired differences.
    standard_error : float
        Standard error of the mean difference.
    statistic : float
        Paired t statistic.
    degrees_of_freedom : int
        Number of matched pairs minus one.
    p_value, adjusted_p_value : float
        Two-sided p-value before and after Bonferroni adjustment.
    family_size : int
        Declared number of contrasts.
    critical_value : float
        Student t quantile for the simultaneous interval.
    interval, marginal_interval : tuple[float, float]
        Simultaneous and single-contrast confidence limits. They coincide
        in a family of one.
    hedges_g : float or None
        Standardized difference using the pooled standard deviation, if
        both groups vary. See :func:`paired_contrast`.
    clipping_bound_low, clipping_bound_high : float or None
        Limits on the mean difference from the matched clipping bounds,
        when available.
    """

    contrast_id: str
    reference: str
    condition: str
    matched_replicates: tuple[str, ...]
    unmatched_replicates: tuple[tuple[str, str], ...]
    reference_mean: float
    condition_mean: float
    estimate: float
    standard_error: float
    statistic: float
    degrees_of_freedom: int
    p_value: float
    adjusted_p_value: float
    family_size: int
    critical_value: float
    interval: tuple[float, float]
    marginal_interval: tuple[float, float]
    hedges_g: float | None
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["inferential"]:
        return "inferential"


@dataclass(frozen=True)
class PairedContrastUnavailable:
    """Summary of a paired contrast for which no test was possible.

    Attributes
    ----------
    contrast_id : str
        Name of this condition versus the reference.
    reference, condition : str
        Groups compared, with the reference subtracted from the condition.
    matched_replicates : tuple[str, ...]
        Shared labels in reference order.
    unmatched_replicates : tuple[tuple[str, str], ...]
        Each unpaired label and the group in which it occurs.
    reference_mean, condition_mean, estimate : float or None
        Matched group means and mean paired difference, all absent
        without a shared replicate.
    family_size : int
        Declared number of contrasts, including this one.
    reason_code : Literal["insufficient_matched_replicates", "degenerate_variance", "clipping_unbounded"]
        Condition that prevented testing.
    detail : str
        Explanation for the reader.
    clipping_bound_low, clipping_bound_high : float or None
        Limits on the mean difference from the matched clipping bounds,
        when available.
    """

    contrast_id: str
    reference: str
    condition: str
    matched_replicates: tuple[str, ...]
    unmatched_replicates: tuple[tuple[str, str], ...]
    reference_mean: float | None
    condition_mean: float | None
    estimate: float | None
    family_size: int
    reason_code: Literal[
        "insufficient_matched_replicates", "degenerate_variance", "clipping_unbounded"
    ]
    detail: str
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"


PairedContrastOutcome = PairedContrastResult | PairedContrastUnavailable


@dataclass(frozen=True)
class RandomizedBlockResult:
    """F test of group effects adjusted for replicate.

    Attributes
    ----------
    statistic : float
        F statistic for adding groups to the replicate model.
    df_num, df_den : int
        Numerator and denominator degrees of freedom.
    p_value : float
        Upper-tail probability under the null hypothesis.
    replicates_used : tuple[str, ...]
        Labels shared by at least two groups.
    replicates_unused : tuple[tuple[str, str], ...]
        Each unshared label and its group. Its own block term would
        absorb the observation, so it contributes nothing to the F.
    groups_left_out : tuple[str, ...]
        Groups with observations but no shared replicate.
    """

    statistic: float
    df_num: int
    df_den: int
    p_value: float
    replicates_used: tuple[str, ...]
    replicates_unused: tuple[tuple[str, str], ...]
    groups_left_out: tuple[str, ...] = ()

    @property
    def status(self) -> Literal["inferential"]:
        return "inferential"


@dataclass(frozen=True)
class RandomizedBlockUnavailable:
    """Reason the group effect could not be tested after adjusting for replicate.

    Attributes
    ----------
    reason_code : Literal["insufficient_units", "degenerate_variance", "clipping_unbounded"]
        Condition that prevented testing.
    detail : str
        Explanation for the reader.
    replicates_used : tuple[str, ...]
        Labels shared by at least two groups.
    replicates_unused : tuple[tuple[str, str], ...]
        Each unshared label and its group. Its own block term would
        absorb the observation, so it contributes nothing to the F.
    groups_left_out : tuple[str, ...]
        Groups with observations but no shared replicate.
    """
    reason_code: Literal["insufficient_units", "degenerate_variance", "clipping_unbounded"]
    detail: str
    replicates_used: tuple[str, ...]
    replicates_unused: tuple[tuple[str, str], ...]
    groups_left_out: tuple[str, ...] = ()

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"


RandomizedBlockOutcome = RandomizedBlockResult | RandomizedBlockUnavailable


@dataclass(frozen=True)
class MatchedReplicatesResult:
    """Paired comparisons and the overall test of group effects.

    Attributes
    ----------
    contrasts : tuple[PairedContrastOutcome, ...]
        Each non-reference group against the reference, in group order.
        Empty when no reference is chosen.
    omnibus : RandomizedBlockOutcome or None
        Randomized-block F test or reason for withholding it for three
        or more groups. None for two groups.
    """
    contrasts: tuple[PairedContrastOutcome, ...]
    omnibus: RandomizedBlockOutcome | None


def _checked(values: BlockValues) -> dict[tuple[str, str], float]:
    checked = {}
    for key, value in values.items():
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"replicate {key[1]!r} of {key[0]!r} has a non-finite value")
        checked[key] = number
    return checked


def _labels(values: Mapping[tuple[str, str], float], group: str) -> tuple[str, ...]:
    return tuple(label for held, label in values if held == group)


def _checked_bounds(
    values: Mapping[tuple[str, str], float], bounds: BlockBounds
) -> dict[tuple[str, str], tuple[float, float]]:
    if set(bounds) != set(values):
        raise ValueError("clipping bounds must key exactly the replicate values")
    checked = {}
    for key, (low, high) in bounds.items():
        low, high = float(low), float(high)
        if math.isnan(low) or math.isnan(high) or not low <= values[key] <= high:
            raise ValueError(
                f"replicate {key[1]!r} of {key[0]!r} has clipping bounds that exclude its value"
            )
        checked[key] = (low, high)
    return checked


def _unbounded(
    bounds: Mapping[tuple[str, str], tuple[float, float]] | None,
    cells: Sequence[tuple[str, str]],
) -> tuple[str, ...]:
    """``"<label> in <group>"`` for each cell whose clipping bound is infinite."""

    if bounds is None:
        return ()
    return tuple(f"{label} in {group}" for group, label in cells if is_unbounded(*bounds[(group, label)]))


def paired_contrast(
    values: BlockValues,
    *,
    reference: str,
    condition: str,
    family_size: int = 1,
    confidence_level: float = 0.95,
    clipping_bounds: BlockBounds | None = None,
) -> PairedContrastOutcome:
    """Compare ``condition`` with ``reference`` over the replicates both hold.

    Parameters
    ----------
    values : BlockValues
        Replicate values keyed by ``(group, replicate label)``.
    reference, condition : str
        The groups compared; the estimate is ``condition`` minus
        ``reference``.
    family_size : int
        ``m``, the number of contrasts in the declared family; at least 1.
    confidence_level : float
        ``1 - alpha``.
    clipping_bounds : BlockBounds or None
        Each replicate's clipping bounds, keying exactly ``values``.

    Returns
    -------
    PairedContrastOutcome
        :class:`PairedContrastUnavailable` with reason
        ``insufficient_matched_replicates`` (fewer than two matched
        replicates), ``degenerate_variance`` (the differences' spread is at
        rounding scale) or ``clipping_unbounded`` (a matched replicate of
        either group has an infinite bound), checked in that order;
        otherwise :class:`PairedContrastResult`.

    Raises
    ------
    ValueError
        If ``family_size < 1``, a value is not finite, or the clipping bounds
        do not key exactly the values, are NaN or exclude their value.

    Notes
    -----
    The unit of analysis is the replicate. The statistic and two-sided p-value are
    ``scipy.stats.ttest_rel``'s on the matched pairs; the adjusted p-value is
    ``min(1, m p)``. The interval is the analytical paired-t interval at
    ``1 - alpha / m`` confidence, which uses the ``1 - alpha / (2 m)``
    quantile on ``n - 1`` degrees of freedom (``n`` matched replicates), so
    p-values and intervals form one Bonferroni family; the marginal interval
    is the same at ``1 - alpha``. Each contrast estimates its own difference
    variance and so assumes nothing about the others.

    The differences are degenerate when their sample standard deviation
    (``ddof=1``) is at most four times float64 machine epsilon times the
    larger absolute group mean,
    ``4 * eps * max(|reference mean|, |condition mean|)``, the bound the
    Welch contrast uses: differences that agree up to floating-point
    rounding (two rates in sevenths, say) would otherwise pass as real
    spread and give an arbitrarily large statistic.

    Hedges' g is the standardized difference of the matched replicate
    values with the groups' pooled standard deviation, the quantity an
    unpaired comparison reports, and is ``None`` when a group's matched
    values do not vary. The clipping bounds of the estimate are the means
    over matched replicates of each pair's condition low minus reference
    high, and condition high minus reference low, taken as the estimate's
    mean is, so they enclose it.
    """

    if family_size < 1:
        raise ValueError("family_size must be at least one")
    checked = _checked(values)
    bounds = None if clipping_bounds is None else _checked_bounds(checked, clipping_bounds)
    reference_labels = _labels(checked, reference)
    condition_labels = _labels(checked, condition)
    matched = tuple(label for label in reference_labels if label in set(condition_labels))
    unmatched = (
        *((label, reference) for label in reference_labels if label not in set(matched)),
        *((label, condition) for label in condition_labels if label not in set(matched)),
    )
    contrast_id = f"{condition}-vs-{reference}"
    reference_values = [checked[(reference, label)] for label in matched]
    condition_values = [checked[(condition, label)] for label in matched]
    differences = np.asarray(condition_values, dtype=np.float64) - np.asarray(
        reference_values, dtype=np.float64
    )
    reference_mean = math.fsum(reference_values) / len(matched) if matched else None
    condition_mean = math.fsum(condition_values) / len(matched) if matched else None
    estimate = float(differences.mean()) if matched else None
    bound_fields: dict[str, float] = {}
    if bounds is not None and matched:
        low = np.asarray([bounds[(condition, label)][0] for label in matched]) - np.asarray(
            [bounds[(reference, label)][1] for label in matched]
        )
        high = np.asarray([bounds[(condition, label)][1] for label in matched]) - np.asarray(
            [bounds[(reference, label)][0] for label in matched]
        )
        bound_fields = {
            "clipping_bound_low": float(low.mean()),
            "clipping_bound_high": float(high.mean()),
        }
    if len(matched) < 2:
        return PairedContrastUnavailable(
            contrast_id,
            reference,
            condition,
            matched,
            unmatched,
            reference_mean,
            condition_mean,
            estimate,
            family_size,
            "insufficient_matched_replicates",
            f"{condition} and {reference} share fewer than two matched replicates "
            f"({len(matched)}), so the difference is summarized and not tested.",
            **bound_fields,
        )
    # Rounding-scale spread is no spread (see the docstring's Notes).
    rounding = 4.0 * sys.float_info.epsilon * max(abs(reference_mean), abs(condition_mean))
    if float(np.std(differences, ddof=1)) <= rounding:
        return PairedContrastUnavailable(
            contrast_id,
            reference,
            condition,
            matched,
            unmatched,
            reference_mean,
            condition_mean,
            estimate,
            family_size,
            "degenerate_variance",
            f"Every matched replicate gives the same {condition} minus {reference} "
            "difference, so its spread is zero and no test is possible.",
            **bound_fields,
        )
    unbounded = _unbounded(
        bounds,
        [(group, label) for label in matched for group in (reference, condition)],
    )
    if unbounded:
        return PairedContrastUnavailable(
            contrast_id,
            reference,
            condition,
            matched,
            unmatched,
            reference_mean,
            condition_mean,
            estimate,
            family_size,
            CLIPPING_UNBOUNDED,
            unbounded_detail(unbounded),
            **bound_fields,
        )
    tested = stats.ttest_rel(condition_values, reference_values)
    alpha = 1.0 - confidence_level
    marginal = paired_difference_t_interval(differences, confidence_level=confidence_level)
    simultaneous = paired_difference_t_interval(
        differences, confidence_level=1.0 - alpha / family_size
    )
    p_value = float(tested.pvalue)
    effect = None
    if min(condition_values) != max(condition_values) and min(reference_values) != max(
        reference_values
    ):
        effect = hedges_g(condition_values, reference_values).hedges_g
    return PairedContrastResult(
        contrast_id=contrast_id,
        reference=reference,
        condition=condition,
        matched_replicates=matched,
        unmatched_replicates=unmatched,
        reference_mean=reference_mean,
        condition_mean=condition_mean,
        estimate=estimate,
        standard_error=simultaneous.standard_error,
        statistic=float(tested.statistic),
        degrees_of_freedom=len(matched) - 1,
        p_value=p_value,
        adjusted_p_value=min(1.0, family_size * p_value),
        family_size=family_size,
        critical_value=float(stats.t.ppf(1.0 - alpha / (2.0 * family_size), len(matched) - 1)),
        interval=(simultaneous.ci_low, simultaneous.ci_high),
        marginal_interval=(marginal.ci_low, marginal.ci_high),
        hedges_g=effect,
        **bound_fields,
    )


def _residual_sum_of_squares(design: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    coefficients, _residuals, rank, _singular = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficients
    return float(residual @ residual), int(rank)


def randomized_block_omnibus(
    values: BlockValues,
    group_ids: Sequence[str],
    clipping_bounds: BlockBounds | None = None,
) -> RandomizedBlockOutcome:
    """Test group effects after adjusting for replicate.

    Parameters
    ----------
    values : BlockValues
        Finite replicate values keyed by (group, replicate label).
    group_ids : Sequence[str]
        Groups represented in the comparison, in reporting order.
    clipping_bounds : BlockBounds or None
        Optional bounds keyed by exactly the same pairs as the values.

    Returns
    -------
    RandomizedBlockOutcome
        F test or reason for withholding it. At least three represented
        groups, two shared replicates and positive degrees of freedom are
        required. A degenerate residual variance or an unbounded clipping
        interval on any included observation also precludes inference.

    Raises
    ------
    ValueError
        If a value is nonfinite, the bounds do not match the value keys,
        or a bound is NaN or excludes its value.

    Notes
    -----
    Use only replicates seen in at least two groups. The group sum of
    squares is sequential, with replicate entered first. The reduced
    model contains the intercept and replicate effects. The full model
    adds group effects. Both fits use ``numpy.linalg.lstsq(rcond=None)``.

    With residual sums of squares ``reduced`` and ``full``, the statistic is
    ``((reduced - full) / df_num) / (full / df_den)``, where ``df_num``
    is the gain in rank and ``df_den`` is the number of observations minus
    the full rank. The upper tail uses ``scipy.stats.f.sf``. The variance
    is treated as degenerate when the total sum of squares is zero or
    ``full <= eps * total``, with float64 machine epsilon.
    """

    checked = _checked(values)
    bounds = None if clipping_bounds is None else _checked_bounds(checked, clipping_bounds)
    groups_by_label: dict[str, list[str]] = {}
    for group, label in checked:
        groups_by_label.setdefault(label, []).append(group)
    used = tuple(label for label, held in groups_by_label.items() if len(held) >= 2)
    unused = tuple((label, held[0]) for label, held in groups_by_label.items() if len(held) < 2)
    cells = [(group, label) for group, label in checked if label in set(used)]
    present = tuple(group for group in group_ids if any(cell[0] == group for cell in cells))
    left_out = tuple(
        group
        for group in group_ids
        if group not in present and any(held == group for held, _label in checked)
    )
    if len(present) < 3 or len(used) < 2:
        return RandomizedBlockUnavailable(
            "insufficient_units",
            "The block F needs at least three groups and at least two replicates "
            "that each span two or more of them.",
            used,
            unused,
            left_out,
        )
    y = np.asarray([checked[cell] for cell in cells], dtype=np.float64)
    intercept = np.ones((len(cells), 1))
    replicate_columns = np.asarray(
        [[float(label == other) for other in used[1:]] for _group, label in cells]
    )
    group_columns = np.asarray(
        [[float(group == other) for other in present[1:]] for group, _label in cells]
    )
    reduced, reduced_rank = _residual_sum_of_squares(np.hstack((intercept, replicate_columns)), y)
    full, full_rank = _residual_sum_of_squares(
        np.hstack((intercept, replicate_columns, group_columns)), y
    )
    df_num = full_rank - reduced_rank
    df_den = len(cells) - full_rank
    if df_num <= 0 or df_den <= 0:
        return RandomizedBlockUnavailable(
            "insufficient_units",
            "The replicates leave no residual degrees of freedom for the block F.",
            used,
            unused,
            left_out,
        )
    total = float(np.sum((y - y.mean()) ** 2))
    # Round-off leaves a residual of order eps^2 times the total sum of
    # squares on an exactly additive table; eps times the total sits far above
    # that and far below any residual real data leaves.
    if total == 0.0 or full <= np.finfo(np.float64).eps * total:
        return RandomizedBlockUnavailable(
            "degenerate_variance",
            "Group and replicate effects explain every value exactly, so no "
            "residual variance is left to test against.",
            used,
            unused,
            left_out,
        )
    unbounded = _unbounded(bounds, cells)
    if unbounded:
        return RandomizedBlockUnavailable(
            CLIPPING_UNBOUNDED,
            unbounded_detail(unbounded, "the groups are not tested together"),
            used,
            unused,
            left_out,
        )
    statistic = ((reduced - full) / df_num) / (full / df_den)
    return RandomizedBlockResult(
        statistic=float(statistic),
        df_num=df_num,
        df_den=df_den,
        p_value=float(stats.f.sf(statistic, df_num, df_den)),
        replicates_used=used,
        replicates_unused=unused,
        groups_left_out=left_out,
    )


def run_matched_replicates_kernel(
    values: BlockValues,
    group_ids: Sequence[str],
    reference: str | None,
    *,
    confidence_level: float = 0.95,
    clipping_bounds: BlockBounds | None = None,
) -> MatchedReplicatesResult:
    """Compare matched groups with paired contrasts and a randomized-block F test.

    Parameters
    ----------
    values : BlockValues
        Finite replicate values keyed by (group, replicate label).
    group_ids : Sequence[str]
        Groups represented in the comparison, in reporting order.
    reference : str or None
        Group subtracted from each other group, or None to omit contrasts.
    confidence_level : float
        Family confidence level in (0, 1).
    clipping_bounds : BlockBounds or None
        Optional bounds keyed by exactly the same pairs as the values.

    Returns
    -------
    MatchedReplicatesResult
        Paired comparisons when a reference is specified and a block F
        outcome for three or more groups. Two groups with no reference
        produce neither.

    Raises
    ------
    ValueError
        If fewer than two groups are declared, names repeat or the reference
        is not among them. Tests also reject nonfinite values and mismatched
        or invalid bounds.

    Notes
    -----
    For ``k`` groups the Bonferroni family has ``m = k - 1`` contrasts,
    including every contrast for which the test is withheld. Each
    :func:`paired_contrast` uses the labels shared by that pair.
    :func:`randomized_block_omnibus` uses all labels shared by two or
    more groups.
    """

    groups = tuple(group_ids)
    if len(groups) < 2 or len(set(groups)) != len(groups):
        raise ValueError("at least two distinct groups are required")
    if reference is not None and reference not in groups:
        raise ValueError(f"reference {reference!r} is not one of the groups")
    contrasts: tuple[PairedContrastOutcome, ...] = ()
    if reference is not None:
        conditions = tuple(group for group in groups if group != reference)
        contrasts = tuple(
            paired_contrast(
                values,
                reference=reference,
                condition=condition,
                family_size=len(conditions),
                confidence_level=confidence_level,
                clipping_bounds=clipping_bounds,
            )
            for condition in conditions
        )
    omnibus = (
        randomized_block_omnibus(values, groups, clipping_bounds) if len(groups) >= 3 else None
    )
    return MatchedReplicatesResult(contrasts, omnibus)


__all__ = [
    "BlockBounds",
    "BlockValues",
    "MatchedReplicatesResult",
    "PairedContrastOutcome",
    "PairedContrastResult",
    "PairedContrastUnavailable",
    "RandomizedBlockOutcome",
    "RandomizedBlockResult",
    "RandomizedBlockUnavailable",
    "paired_contrast",
    "randomized_block_omnibus",
    "run_matched_replicates_kernel",
]
