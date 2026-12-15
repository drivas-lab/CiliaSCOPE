"""Hypothesis-test wrappers for cohort-level comparisons.

Each result identifies its multiple-testing family. A sensitivity alternative
uses the declared family identifier with the reserved suffix
``__sensitivity_alternative`` so that its p-value stays out of the declared
family's correction.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from ciliascope.analysis.statistics._common import (
    _finite_array,
    _validate_confidence_level,
)
from ciliascope.contracts.validators import require_text

TestKind = Literal[
    "welch_t",
    "mann_whitney_u",
    "one_way_anova",
    "kruskal_wallis",
    "tukey_kramer",
]
MtcFamilyRole = Literal["declared", "sensitivity_alternative"]
_SENSITIVITY_SUFFIX = "__sensitivity_alternative"


@dataclass(frozen=True)
class HypothesisTestResult:
    """One raw p-value that belongs to one multiple-testing family.

    Attributes
    ----------
    property_name : str
        Property tested.
    test_kind : TestKind
        The test that produced the p-value.
    analysis_family_id : str
        Declared analysis family.
    mtc_family_id : str
        Family the p-value is corrected in (see the module docstring).
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.
    group_names : tuple[str, ...]
        Groups compared; ``(condition, reference)`` for a two-group test.
    n_by_group : tuple[int, ...]
        Finite values per group, in ``group_names`` order.
    statistic_name : str
        ``"t"``, ``"U"``, ``"F"`` or ``"H"``.
    statistic : float
        The test statistic.
    p_value : float
        Raw p-value, two-sided for Welch and Mann-Whitney and upper-tail
        for the ANOVA F and Kruskal-Wallis H statistics.
    reference_api : str
        The computation the statistic comes from.
    df, mean_difference, ci_low, ci_high : float or None
        Welch-Satterthwaite degrees of freedom, condition-minus-reference
        mean difference and confidence limits for the Welch test. These
        fields are ``None`` for rank-based and omnibus tests.
    """

    property_name: str
    test_kind: TestKind
    analysis_family_id: str
    mtc_family_id: str
    mtc_family_role: MtcFamilyRole
    group_names: tuple[str, ...]
    n_by_group: tuple[int, ...]
    statistic_name: str
    statistic: float
    p_value: float
    reference_api: str
    df: float | None = None
    mean_difference: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass(frozen=True)
class PairwiseTestResult:
    """One pairwise comparison and its multiple-testing family.

    Attributes
    ----------
    property_name, analysis_family_id, mtc_family_id : str
        As in :class:`HypothesisTestResult`.
    test_kind : TestKind
        The post-hoc procedure.
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.
    group_a, group_b : str
        The pair compared; the statistic is ``group_a`` minus ``group_b``.
    n_a, n_b : int
        Finite values in each group.
    statistic_name : str
        Name of the statistic, ``"mean_difference"`` for Tukey-Kramer.
    statistic : float
        The pairwise statistic.
    p_value : float
        For Tukey-Kramer, the studentized-range p-value accounting for
        all pairwise comparisons among the groups.
    reference_api : str
        The library call that computed it.
    ci_low, ci_high : float or None
        Simultaneous confidence interval on the pairwise statistic.
    """

    property_name: str
    test_kind: TestKind
    analysis_family_id: str
    mtc_family_id: str
    mtc_family_role: MtcFamilyRole
    group_a: str
    group_b: str
    n_a: int
    n_b: int
    statistic_name: str
    statistic: float
    p_value: float
    reference_api: str
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass(frozen=True)
class WelchContrastEstimate:
    """A complete condition-minus-reference Welch-Satterthwaite contrast.

    Attributes
    ----------
    reference_mean, condition_mean : float
        Group means, multiplied by ``value_scale``.
    estimate : float
        ``condition_mean - reference_mean``.
    standard_error : float
        Welch standard error of the estimate, multiplied by ``value_scale``.
    statistic : float
        Welch t statistic, independent of ``value_scale``.
    degrees_of_freedom : float
        Welch-Satterthwaite degrees of freedom.
    p_value : float
        Two-sided p-value.
    confidence_interval : tuple[float, float]
        Interval on ``estimate``, multiplied by ``value_scale``.
    n_reference, n_condition : int
        Number of randomized units per group.
    """

    reference_mean: float
    condition_mean: float
    estimate: float
    standard_error: float
    statistic: float
    degrees_of_freedom: float
    p_value: float
    confidence_interval: tuple[float, float]
    n_reference: int
    n_condition: int

    @property
    def status(self) -> Literal["inferential"]:
        """Mark a contrast with a test and confidence interval."""
        return "inferential"


@dataclass(frozen=True)
class WelchContrastUnavailable:
    """Finite group summaries that do not support a Welch contrast.

    Attributes
    ----------
    reference_mean, condition_mean, estimate : float
        As in :class:`WelchContrastEstimate`.
    n_reference, n_condition : int
        Number of randomized units per group.
    reason_code : {"insufficient_randomized_units", "degenerate_variance"}
        A group has fewer than two units, or the variance of the contrast is
        zero up to floating-point rounding.
    """

    reference_mean: float
    condition_mean: float
    estimate: float
    n_reference: int
    n_condition: int
    reason_code: Literal["insufficient_randomized_units", "degenerate_variance"]

    @property
    def status(self) -> Literal["descriptive_only"]:
        """Mark group summaries without an inferential contrast."""
        return "descriptive_only"


CanonicalWelchResult = WelchContrastEstimate | WelchContrastUnavailable


def welch_satterthwaite_contrast(
    reference_values: Sequence[float],
    condition_values: Sequence[float],
    *,
    confidence_level: float = 0.95,
    value_scale: float = 1.0,
) -> CanonicalWelchResult:
    """Estimate one two-sided Welch contrast over randomized-unit values.

    Parameters
    ----------
    reference_values, condition_values : Sequence[float]
        One-dimensional finite values, one per randomized unit; at least one
        each.
    confidence_level : float
        Two-sided confidence level in (0, 1).
    value_scale : float
        Finite positive factor applied to the reported means, estimate,
        standard error and interval; the statistic, degrees of freedom and
        p-value do not depend on it.

    Returns
    -------
    WelchContrastEstimate or WelchContrastUnavailable
        Unavailable, with the group means and estimate, when a group has
        fewer than two values or the contrast variance is degenerate.

    Raises
    ------
    TypeError
        If ``confidence_level`` or ``value_scale`` is not a real number
        (``bool`` is refused for ``value_scale``).
    ValueError
        If ``confidence_level`` is outside (0, 1), ``value_scale`` is not
        finite and positive, a group is not one-dimensional and finite or is
        empty, the degrees-of-freedom denominator is nonpositive or
        non-finite, the p-value lies outside [0, 1], or the degrees of
        freedom, statistic, p-value, standard error or interval bounds
        are non-finite.

    Notes
    -----
    With ``v_r = s_r^2 / n_r`` and ``v_c = s_c^2 / n_c`` (sample variances,
    ``ddof=1``), ``SE = sqrt(v_r + v_c)``, ``t = (mean_c - mean_r) / SE``,
    degrees of freedom ``(v_r + v_c)^2 / (v_r^2/(n_r - 1) + v_c^2/(n_c - 1))``,
    the two-sided p-value ``2 · scipy.stats.t.sf(|t|, df)`` and the interval
    ``estimate ± t_{1-a/2, df} · SE`` with ``a = 1 - confidence_level``.

    The contrast is degenerate when
    ``SE <= 4 · eps · max(|mean_r|, |mean_c|)`` (float64 ``eps``, unscaled
    means): replicate means that agree up to floating-point rounding leave a
    variance at the square of that rounding, which would otherwise pass as a
    real spread and yield an arbitrarily large statistic.
    """

    _validate_confidence_level(confidence_level)
    if isinstance(value_scale, bool) or not isinstance(value_scale, (int, float)):
        raise TypeError("value_scale must be a real number")
    scale = float(value_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("value_scale must be finite and strictly positive")
    reference = _finite_array(reference_values, name="reference")
    condition = _finite_array(condition_values, name="condition")
    _require_min_size(reference, "reference", minimum=1)
    _require_min_size(condition, "condition", minimum=1)

    reference_mean = float(np.mean(reference)) * scale
    condition_mean = float(np.mean(condition)) * scale
    estimate = condition_mean - reference_mean
    if reference.size < 2 or condition.size < 2:
        return WelchContrastUnavailable(
            reference_mean=reference_mean,
            condition_mean=condition_mean,
            estimate=estimate,
            n_reference=int(reference.size),
            n_condition=int(condition.size),
            reason_code="insufficient_randomized_units",
        )

    reference_component = float(np.var(reference, ddof=1)) / reference.size
    condition_component = float(np.var(condition, ddof=1)) / condition.size
    contrast_variance = reference_component + condition_component
    # Rounding floor for a degenerate contrast variance; see Notes.
    rounding = (
        4.0
        * sys.float_info.epsilon
        * max(abs(float(np.mean(reference))), abs(float(np.mean(condition))))
    )
    if math.sqrt(contrast_variance) <= rounding:
        return WelchContrastUnavailable(
            reference_mean=reference_mean,
            condition_mean=condition_mean,
            estimate=estimate,
            n_reference=int(reference.size),
            n_condition=int(condition.size),
            reason_code="degenerate_variance",
        )

    raw_estimate = float(np.mean(condition)) - float(np.mean(reference))
    raw_standard_error = math.sqrt(contrast_variance)
    statistic = raw_estimate / raw_standard_error
    degrees_denominator = reference_component**2 / (reference.size - 1) + condition_component**2 / (
        condition.size - 1
    )
    if degrees_denominator <= 0.0 or not math.isfinite(degrees_denominator):
        raise ValueError("Welch t degrees-of-freedom denominator must be positive")
    degrees = contrast_variance**2 / degrees_denominator
    p_value = float(2.0 * stats.t.sf(abs(statistic), degrees))
    _require_finite_test_output(statistic, p_value, "Welch t")
    standard_error = math.sqrt(contrast_variance) * scale
    critical = float(stats.t.ppf(1.0 - (1.0 - confidence_level) / 2.0, degrees))
    ci_low = (raw_estimate - critical * raw_standard_error) * scale
    ci_high = (raw_estimate + critical * raw_standard_error) * scale
    for label, value in (
        ("standard error", standard_error),
        ("degrees of freedom", degrees),
        ("confidence interval bound", ci_low),
        ("confidence interval bound", ci_high),
    ):
        if not math.isfinite(value):
            raise ValueError(f"Welch t {label} must be finite")
    return WelchContrastEstimate(
        reference_mean=reference_mean,
        condition_mean=condition_mean,
        estimate=estimate,
        standard_error=standard_error,
        statistic=statistic,
        degrees_of_freedom=degrees,
        p_value=p_value,
        confidence_interval=(ci_low, ci_high),
        n_reference=int(reference.size),
        n_condition=int(condition.size),
    )


def welch_t_test(
    property_name: str,
    analysis_family_id: str,
    reference_group_name: str,
    reference_values: Sequence[float],
    condition_group_name: str,
    condition_values: Sequence[float],
    *,
    mtc_family_role: MtcFamilyRole = "declared",
    confidence_level: float = 0.95,
) -> HypothesisTestResult:
    """Run a condition-minus-reference Welch t test.

    Parameters
    ----------
    property_name, analysis_family_id : str
        Property tested and its declared analysis family, non-empty.
    reference_group_name, condition_group_name : str
        Group names, non-empty.
    reference_values, condition_values : Sequence[float]
        One-dimensional finite values, at least two per group.
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.
    confidence_level : float
        Two-sided confidence level in (0, 1).

    Returns
    -------
    HypothesisTestResult
        ``statistic_name="t"``, with ``df``, ``mean_difference`` and the
        interval populated.

    Raises
    ------
    TypeError
        If a name is not a ``str`` or ``confidence_level`` is not a real
        number.
    ValueError
        If :func:`welch_satterthwaite_contrast` raises or returns
        :class:`WelchContrastUnavailable`, a name is empty, the family
        identifier ends in the reserved sensitivity suffix, or the role is
        unknown.

    Notes
    -----
    Computed by :func:`welch_satterthwaite_contrast` with ``value_scale=1``.
    The confidence interval is on the mean difference (condition minus
    reference, matching the ``statistic`` sign); the degrees of freedom are
    the Welch-Satterthwaite value computed from the two variance components.
    """

    contrast = welch_satterthwaite_contrast(
        reference_values,
        condition_values,
        confidence_level=confidence_level,
    )
    if not isinstance(contrast, WelchContrastEstimate):
        raise ValueError(f"Welch t is unavailable: {contrast.reason_code}")
    return HypothesisTestResult(
        property_name=require_text(property_name, "property_name"),
        test_kind="welch_t",
        analysis_family_id=require_text(analysis_family_id, "analysis_family_id"),
        mtc_family_id=_mtc_family_id(analysis_family_id, mtc_family_role),
        mtc_family_role=mtc_family_role,
        group_names=(
            require_text(condition_group_name, "condition_group_name"),
            require_text(reference_group_name, "reference_group_name"),
        ),
        n_by_group=(contrast.n_condition, contrast.n_reference),
        statistic_name="t",
        statistic=contrast.statistic,
        p_value=contrast.p_value,
        reference_api="closed-form Welch-Satterthwaite with scipy.stats.t",
        df=contrast.degrees_of_freedom,
        mean_difference=contrast.estimate,
        ci_low=contrast.confidence_interval[0],
        ci_high=contrast.confidence_interval[1],
    )


def mann_whitney_u_test(
    property_name: str,
    analysis_family_id: str,
    reference_group_name: str,
    reference_values: Sequence[float],
    condition_group_name: str,
    condition_values: Sequence[float],
    *,
    mtc_family_role: MtcFamilyRole = "declared",
) -> HypothesisTestResult:
    """Run a two-sided Mann-Whitney U test with explicit asymptotic settings.

    Parameters
    ----------
    property_name, analysis_family_id : str
        Property tested and its declared analysis family, non-empty.
    reference_group_name, condition_group_name : str
        Group names, non-empty.
    reference_values, condition_values : Sequence[float]
        One-dimensional finite values, at least one per group.
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.

    Returns
    -------
    HypothesisTestResult
        ``statistic_name="U"``, the U statistic of the condition sample.

    Raises
    ------
    TypeError
        If a name is not a ``str``.
    ValueError
        If a group is not one-dimensional and finite or is empty, the
        statistic or p-value is not finite or the p-value is outside [0, 1],
        a name is empty, the family identifier ends in the reserved
        sensitivity suffix, or the role is unknown.

    Notes
    -----
    ``scipy.stats.mannwhitneyu(condition, reference, alternative="two-sided",
    method="asymptotic", use_continuity=True)``: the normal approximation
    with continuity correction at every sample size.
    """

    condition = _finite_array(condition_values, name=condition_group_name)
    reference = _finite_array(reference_values, name=reference_group_name)
    _require_min_size(condition, condition_group_name, minimum=1)
    _require_min_size(reference, reference_group_name, minimum=1)
    result = stats.mannwhitneyu(
        condition,
        reference,
        alternative="two-sided",
        method="asymptotic",
        use_continuity=True,
    )
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    _require_finite_test_output(statistic, p_value, "Mann-Whitney U")
    return HypothesisTestResult(
        property_name=require_text(property_name, "property_name"),
        test_kind="mann_whitney_u",
        analysis_family_id=require_text(analysis_family_id, "analysis_family_id"),
        mtc_family_id=_mtc_family_id(analysis_family_id, mtc_family_role),
        mtc_family_role=mtc_family_role,
        group_names=(
            require_text(condition_group_name, "condition_group_name"),
            require_text(reference_group_name, "reference_group_name"),
        ),
        n_by_group=(int(condition.size), int(reference.size)),
        statistic_name="U",
        statistic=statistic,
        p_value=p_value,
        reference_api=("scipy.stats.mannwhitneyu(method='asymptotic', use_continuity=True)"),
    )


def one_way_anova_test(
    property_name: str,
    analysis_family_id: str,
    groups: Mapping[str, Sequence[float]],
    *,
    mtc_family_role: MtcFamilyRole = "declared",
) -> HypothesisTestResult:
    """Run one-way ANOVA over three or more groups.

    Parameters
    ----------
    property_name, analysis_family_id : str
        Property tested and its declared analysis family, non-empty.
    groups : Mapping[str, Sequence[float]]
        Three or more named groups of one-dimensional finite values, at
        least two values each.
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.

    Returns
    -------
    HypothesisTestResult
        ``statistic_name="F"`` from ``scipy.stats.f_oneway``.

    Raises
    ------
    TypeError
        If ``groups`` is not a mapping or a name is not a ``str``.
    ValueError
        If there are fewer than three groups, a group is not one-dimensional
        and finite or is too small, the statistic or p-value is not finite or
        the p-value is outside [0, 1], a name is empty, the family identifier
        ends in the reserved sensitivity suffix, or the role is unknown.
    """

    group_names, arrays = _validated_groups(groups, minimum_size=2)
    result = stats.f_oneway(*arrays)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    _require_finite_test_output(statistic, p_value, "one-way ANOVA")
    return HypothesisTestResult(
        property_name=require_text(property_name, "property_name"),
        test_kind="one_way_anova",
        analysis_family_id=require_text(analysis_family_id, "analysis_family_id"),
        mtc_family_id=_mtc_family_id(analysis_family_id, mtc_family_role),
        mtc_family_role=mtc_family_role,
        group_names=group_names,
        n_by_group=tuple(int(array.size) for array in arrays),
        statistic_name="F",
        statistic=statistic,
        p_value=p_value,
        reference_api="scipy.stats.f_oneway",
    )


def kruskal_wallis_test(
    property_name: str,
    analysis_family_id: str,
    groups: Mapping[str, Sequence[float]],
    *,
    mtc_family_role: MtcFamilyRole = "declared",
) -> HypothesisTestResult:
    """Run a Kruskal-Wallis omnibus test over three or more groups.

    Parameters
    ----------
    property_name, analysis_family_id : str
        Property tested and its declared analysis family, non-empty.
    groups : Mapping[str, Sequence[float]]
        Three or more named groups of one-dimensional finite values, at
        least one value each.
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.

    Returns
    -------
    HypothesisTestResult
        ``statistic_name="H"`` from ``scipy.stats.kruskal``.

    Raises
    ------
    TypeError
        If ``groups`` is not a mapping or a name is not a ``str``.
    ValueError
        If there are fewer than three groups, a group is empty, not
        one-dimensional or non-finite, a name is empty, the family id has
        the reserved sensitivity suffix or the role is unknown. The test
        also rejects a non-finite statistic or p-value and any p-value
        outside [0, 1].
    """

    group_names, arrays = _validated_groups(groups, minimum_size=1)
    result = stats.kruskal(*arrays)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    _require_finite_test_output(statistic, p_value, "Kruskal-Wallis")
    return HypothesisTestResult(
        property_name=require_text(property_name, "property_name"),
        test_kind="kruskal_wallis",
        analysis_family_id=require_text(analysis_family_id, "analysis_family_id"),
        mtc_family_id=_mtc_family_id(analysis_family_id, mtc_family_role),
        mtc_family_role=mtc_family_role,
        group_names=group_names,
        n_by_group=tuple(int(array.size) for array in arrays),
        statistic_name="H",
        statistic=statistic,
        p_value=p_value,
        reference_api="scipy.stats.kruskal",
    )


def tukey_kramer_test(
    property_name: str,
    analysis_family_id: str,
    groups: Mapping[str, Sequence[float]],
    *,
    confidence_level: float = 0.95,
    mtc_family_role: MtcFamilyRole = "declared",
) -> tuple[PairwiseTestResult, ...]:
    """Run Tukey-Kramer post-hoc comparisons over three or more groups.

    Parameters
    ----------
    property_name, analysis_family_id : str
        Property tested and its declared analysis family, non-empty.
    groups : Mapping[str, Sequence[float]]
        Three or more named groups of one-dimensional finite values, at
        least two values each.
    confidence_level : float
        Simultaneous two-sided confidence level in (0, 1).
    mtc_family_role : MtcFamilyRole
        ``"declared"`` or ``"sensitivity_alternative"``.

    Returns
    -------
    tuple[PairwiseTestResult, ...]
        One result per unordered pair, in mapping order (first with second,
        first with third, ...); the statistic is the mean of ``group_a``
        minus the mean of ``group_b``.

    Raises
    ------
    TypeError
        If ``groups`` is not a mapping, a name is not a ``str`` or
        ``confidence_level`` is not a real number.
    ValueError
        If ``confidence_level`` is outside (0, 1), a group or family check of
        :func:`one_way_anova_test` fails, a statistic or p-value is non-finite,
        a p-value lies outside [0, 1], or an interval bound is missing or
        non-finite.

    Notes
    -----
    ``scipy.stats.tukey_hsd(*groups, equal_var=True)``, which for unequal
    group sizes is the Tukey-Kramer procedure; intervals come from its
    ``confidence_interval(confidence_level)``.
    """

    _validate_confidence_level(confidence_level)
    group_names, arrays = _validated_groups(groups, minimum_size=2)
    result = stats.tukey_hsd(*arrays, equal_var=True)
    interval = result.confidence_interval(confidence_level=confidence_level)
    rows: list[PairwiseTestResult] = []
    for left in range(len(group_names)):
        for right in range(left + 1, len(group_names)):
            rows.append(
                PairwiseTestResult(
                    property_name=require_text(property_name, "property_name"),
                    test_kind="tukey_kramer",
                    analysis_family_id=require_text(
                        analysis_family_id,
                        "analysis_family_id",
                    ),
                    mtc_family_id=_mtc_family_id(analysis_family_id, mtc_family_role),
                    mtc_family_role=mtc_family_role,
                    group_a=group_names[left],
                    group_b=group_names[right],
                    n_a=int(arrays[left].size),
                    n_b=int(arrays[right].size),
                    statistic_name="mean_difference",
                    statistic=float(result.statistic[left, right]),
                    p_value=float(result.pvalue[left, right]),
                    ci_low=float(interval.low[left, right]),
                    ci_high=float(interval.high[left, right]),
                    reference_api="scipy.stats.tukey_hsd(equal_var=True)",
                )
            )
    for row in rows:
        _require_finite_test_output(row.statistic, row.p_value, "Tukey-Kramer")
        if row.ci_low is None or row.ci_high is None:
            raise ValueError("Tukey-Kramer confidence interval is missing")
        if not math.isfinite(row.ci_low) or not math.isfinite(row.ci_high):
            raise ValueError("Tukey-Kramer confidence interval must be finite")
    return tuple(rows)


def _validated_groups(
    groups: Mapping[str, Sequence[float]],
    *,
    minimum_size: int,
) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
    """Validate the three or more named groups an omnibus or post-hoc test needs."""

    if not isinstance(groups, Mapping):
        raise TypeError("groups must be a mapping of group names to values")
    if len(groups) < 3:
        raise ValueError("test requires at least three groups")
    group_names: list[str] = []
    arrays: list[np.ndarray] = []
    for group_name, values in groups.items():
        name = require_text(group_name, "group_name")
        array = _finite_array(values, name=name)
        _require_min_size(array, name, minimum=minimum_size)
        group_names.append(name)
        arrays.append(array)
    return (tuple(group_names), tuple(arrays))


def _require_min_size(array: np.ndarray, name: str, *, minimum: int) -> None:
    if array.size < minimum:
        raise ValueError(f"{name} requires at least {minimum} finite values")


def _mtc_family_id(
    analysis_family_id: str,
    role: MtcFamilyRole,
) -> str:
    family_id = require_text(analysis_family_id, "analysis_family_id")
    if family_id.endswith(_SENSITIVITY_SUFFIX):
        raise ValueError(f"analysis_family_id uses the reserved suffix {_SENSITIVITY_SUFFIX!r}")
    if role == "declared":
        return family_id
    if role == "sensitivity_alternative":
        return f"{family_id}{_SENSITIVITY_SUFFIX}"
    raise ValueError(f"unsupported mtc_family_role {role!r}")


def _require_finite_test_output(
    statistic: float,
    p_value: float,
    test_name: str,
) -> None:
    if not math.isfinite(statistic):
        raise ValueError(f"{test_name} statistic must be finite")
    if not math.isfinite(p_value):
        raise ValueError(f"{test_name} p-value must be finite")
    if p_value < 0.0 or p_value > 1.0:
        raise ValueError(f"{test_name} p-value must be in [0, 1]")
