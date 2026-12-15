"""Bootstrap confidence intervals for cohort-level comparisons."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from ciliascope.analysis.aggregation import AggregationRow
from ciliascope.analysis.statistics._common import (
    _finite_array,
    _validate_confidence_level,
)

DEFAULT_BCA_RESAMPLES = 1999
DEFAULT_MIN_CLUSTERS = 5
BootstrapMethod = Literal["bca", "analytical_welch_t", "analytical_paired_t"]


@dataclass(frozen=True)
class BootstrapConfidenceInterval:
    """Two-sided interval with NaN for undefined uncertainty. Analytical intervals
    report zero resamples even after an attempted bootstrap.
    """

    statistic: float
    ci_low: float
    ci_high: float
    standard_error: float
    confidence_level: float
    n_resamples: int
    method: BootstrapMethod


@dataclass(frozen=True)
class StratifiedClusterBootstrapResult:
    """Condition minus reference, counting missing clusters separately. The refusal
    reason records why Welch replaced BCa.
    """

    property_name: str
    condition: str
    reference_condition: str
    n_condition_clusters: int
    n_reference_clusters: int
    n_missing_condition_clusters: int
    n_missing_reference_clusters: int
    mean_difference: float
    ci_low: float
    ci_high: float
    standard_error: float
    confidence_level: float
    n_resamples: int
    method: BootstrapMethod
    bca_refused_reason: str | None = None


def bca_confidence_interval(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    confidence_level: float = 0.95,
    n_resamples: int = DEFAULT_BCA_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> BootstrapConfidenceInterval:
    """Two-sided BCa interval on at least two finite observations. Non-finite bounds or
    standard error raise ValueError.
    """

    _validate_confidence_level(confidence_level)
    _validate_n_resamples(n_resamples)
    data = _finite_array(values, name="values")
    if data.size < 2:
        raise ValueError("BCa confidence intervals require at least two values")
    scipy_result = _scipy_bootstrap(
        (data,),
        statistic,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        rng=rng,
    )
    _require_finite_bootstrap_result(scipy_result)
    return BootstrapConfidenceInterval(
        statistic=float(statistic(data)),
        ci_low=float(scipy_result.confidence_interval.low),
        ci_high=float(scipy_result.confidence_interval.high),
        standard_error=float(scipy_result.standard_error),
        confidence_level=float(confidence_level),
        n_resamples=int(n_resamples),
        method="bca",
    )


def paired_difference_t_interval(
    differences: Sequence[float] | np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> BootstrapConfidenceInterval:
    """Two-sided t interval for the mean paired difference. One pair gives NaN
    uncertainty. Identical differences across multiple pairs give a point interval.
    """
    _validate_confidence_level(confidence_level)
    values = _finite_array(differences, name="differences")
    if values.size == 0:
        raise ValueError("paired-difference interval requires at least one value")
    mean_difference = float(values.mean())
    if values.size < 2:
        return BootstrapConfidenceInterval(
            statistic=mean_difference,
            ci_low=math.nan,
            ci_high=math.nan,
            standard_error=math.nan,
            confidence_level=float(confidence_level),
            n_resamples=0,
            method="analytical_paired_t",
        )
    standard_error = float(np.std(values, ddof=1) / math.sqrt(values.size))
    if standard_error == 0.0:
        return BootstrapConfidenceInterval(
            statistic=mean_difference,
            ci_low=mean_difference,
            ci_high=mean_difference,
            standard_error=0.0,
            confidence_level=float(confidence_level),
            n_resamples=0,
            method="analytical_paired_t",
        )
    alpha = 1.0 - confidence_level
    t_quantile = float(stats.t.ppf(1.0 - alpha / 2.0, values.size - 1))
    margin = t_quantile * standard_error
    return BootstrapConfidenceInterval(
        statistic=mean_difference,
        ci_low=mean_difference - margin,
        ci_high=mean_difference + margin,
        standard_error=standard_error,
        confidence_level=float(confidence_level),
        n_resamples=0,
        method="analytical_paired_t",
    )


def paired_difference_interval(
    differences: Sequence[float] | np.ndarray,
    *,
    confidence_level: float = 0.95,
    n_resamples: int = DEFAULT_BCA_RESAMPLES,
    rng: np.random.Generator | None = None,
    min_clusters: int = DEFAULT_MIN_CLUSTERS,
) -> BootstrapConfidenceInterval:
    """Use BCa on paired differences, falling back to a paired t interval below
    min_clusters or for non-finite bootstrap uncertainty.
    """
    _validate_confidence_level(confidence_level)
    _validate_n_resamples(n_resamples)
    values = _finite_array(differences, name="differences")
    if values.size == 0:
        raise ValueError("paired-difference interval requires at least one value")
    if values.size < min_clusters:
        return paired_difference_t_interval(values, confidence_level=confidence_level)
    scipy_result = _scipy_bootstrap(
        (values,),
        np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        rng=rng,
    )
    if not _bootstrap_result_is_finite(scipy_result):
        return paired_difference_t_interval(values, confidence_level=confidence_level)
    return BootstrapConfidenceInterval(
        statistic=float(values.mean()),
        ci_low=float(scipy_result.confidence_interval.low),
        ci_high=float(scipy_result.confidence_interval.high),
        standard_error=float(scipy_result.standard_error),
        confidence_level=float(confidence_level),
        n_resamples=int(n_resamples),
        method="bca",
    )


def stratified_cluster_bca_mean_difference(
    rows: Sequence[AggregationRow],
    *,
    condition: str,
    reference_condition: str,
    property_name: str,
    confidence_level: float = 0.95,
    n_resamples: int = DEFAULT_BCA_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> StratifiedClusterBootstrapResult:
    """Estimate mean condition minus mean reference by resampling units independently
    within each condition. Use one unit of inference and unique IDs per condition.
    Count NaN as missing and reject infinities.

    Each condition needs two finite clusters. Use Welch when either has fewer than
    five or BCa gives non-finite uncertainty. Zero Welch standard error gives a point
    interval.
    """

    _validate_confidence_level(confidence_level)
    _validate_n_resamples(n_resamples)
    if condition == reference_condition:
        raise ValueError("condition and reference_condition must be distinct")
    if not property_name:
        raise ValueError("property_name must be non-empty")
    _validate_single_unit_of_inference(
        rows,
        property_name=property_name,
        conditions=(condition, reference_condition),
    )
    condition_values, condition_missing = _values_for_condition(
        rows,
        condition=condition,
        property_name=property_name,
    )
    reference_values, reference_missing = _values_for_condition(
        rows,
        condition=reference_condition,
        property_name=property_name,
    )
    if condition_values.size < 2 or reference_values.size < 2:
        raise ValueError("mean-difference CI requires at least two finite clusters")

    mean_difference = _mean_difference(condition_values, reference_values)
    if (
        condition_values.size < DEFAULT_MIN_CLUSTERS
        or reference_values.size < DEFAULT_MIN_CLUSTERS
    ):
        interval = _welch_t_interval(
            condition_values,
            reference_values,
            confidence_level=confidence_level,
        )
        return StratifiedClusterBootstrapResult(
            property_name=property_name,
            condition=condition,
            reference_condition=reference_condition,
            n_condition_clusters=int(condition_values.size),
            n_reference_clusters=int(reference_values.size),
            n_missing_condition_clusters=condition_missing,
            n_missing_reference_clusters=reference_missing,
            mean_difference=mean_difference,
            ci_low=interval.ci_low,
            ci_high=interval.ci_high,
            standard_error=interval.standard_error,
            confidence_level=float(confidence_level),
            n_resamples=0,
            method="analytical_welch_t",
            bca_refused_reason=(
                "BCa cluster bootstrap requires at least "
                f"{DEFAULT_MIN_CLUSTERS} finite clusters per condition"
            ),
        )

    scipy_result = _scipy_bootstrap(
        (condition_values, reference_values),
        _vectorized_mean_difference,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        vectorized=True,
        rng=rng,
    )
    if not _bootstrap_result_is_finite(scipy_result):
        interval = _welch_t_interval(
            condition_values,
            reference_values,
            confidence_level=confidence_level,
        )
        return StratifiedClusterBootstrapResult(
            property_name=property_name,
            condition=condition,
            reference_condition=reference_condition,
            n_condition_clusters=int(condition_values.size),
            n_reference_clusters=int(reference_values.size),
            n_missing_condition_clusters=condition_missing,
            n_missing_reference_clusters=reference_missing,
            mean_difference=mean_difference,
            ci_low=interval.ci_low,
            ci_high=interval.ci_high,
            standard_error=interval.standard_error,
            confidence_level=float(confidence_level),
            n_resamples=0,
            method="analytical_welch_t",
            bca_refused_reason=(
                "BCa cluster bootstrap produced a non-finite confidence interval"
            ),
        )
    return StratifiedClusterBootstrapResult(
        property_name=property_name,
        condition=condition,
        reference_condition=reference_condition,
        n_condition_clusters=int(condition_values.size),
        n_reference_clusters=int(reference_values.size),
        n_missing_condition_clusters=condition_missing,
        n_missing_reference_clusters=reference_missing,
        mean_difference=mean_difference,
        ci_low=float(scipy_result.confidence_interval.low),
        ci_high=float(scipy_result.confidence_interval.high),
        standard_error=float(scipy_result.standard_error),
        confidence_level=float(confidence_level),
        n_resamples=int(n_resamples),
        method="bca",
    )


def _scipy_bootstrap(
    data: tuple[np.ndarray, ...],
    statistic: Callable[..., np.ndarray | float],
    *,
    confidence_level: float,
    n_resamples: int,
    rng: np.random.Generator | None,
    vectorized: bool | None = None,
) -> stats.BootstrapResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", stats.DegenerateDataWarning)
        return stats.bootstrap(
            data,
            statistic,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            vectorized=vectorized,
            paired=False,
            method="BCa",
            rng=rng,
        )


def _bootstrap_result_is_finite(result: stats.BootstrapResult) -> bool:
    return all(
        math.isfinite(float(value))
        for value in (
            result.confidence_interval.low,
            result.confidence_interval.high,
            result.standard_error,
        )
    )


def _require_finite_bootstrap_result(result: stats.BootstrapResult) -> None:
    if not _bootstrap_result_is_finite(result):
        raise ValueError("SciPy did not return a finite BCa confidence interval")


def _validate_single_unit_of_inference(
    rows: Sequence[AggregationRow],
    *,
    property_name: str,
    conditions: tuple[str, str],
) -> None:
    units = {
        row.unit_of_inference
        for row in rows
        if row.property_name == property_name and row.condition in conditions
    }
    if len(units) > 1:
        raise ValueError("bootstrap rows must share the same unit_of_inference")


def _values_for_condition(
    rows: Sequence[AggregationRow],
    *,
    condition: str,
    property_name: str,
) -> tuple[np.ndarray, int]:
    values: list[float] = []
    seen_units: set[str] = set()
    missing = 0
    for row in rows:
        if row.property_name != property_name or row.condition != condition:
            continue
        if row.unit_id in seen_units:
            raise ValueError(
                f"duplicate unit_id {row.unit_id!r} for condition {condition!r}"
            )
        seen_units.add(row.unit_id)
        value = float(row.value)
        if math.isnan(value):
            missing += 1
            continue
        if not math.isfinite(value):
            raise ValueError(f"{property_name} values must be finite or NaN missing")
        values.append(value)
    if not seen_units:
        raise ValueError(
            f"no rows for property {property_name!r} and condition {condition!r}"
        )
    return (np.asarray(values, dtype=np.float64), missing)


def _welch_t_interval(
    condition_values: np.ndarray,
    reference_values: np.ndarray,
    *,
    confidence_level: float,
) -> BootstrapConfidenceInterval:
    mean_difference = _mean_difference(condition_values, reference_values)
    variance_condition = float(np.var(condition_values, ddof=1))
    variance_reference = float(np.var(reference_values, ddof=1))
    condition_component = variance_condition / condition_values.size
    reference_component = variance_reference / reference_values.size
    standard_error = math.sqrt(condition_component + reference_component)
    if standard_error == 0.0:
        return BootstrapConfidenceInterval(
            statistic=mean_difference,
            ci_low=mean_difference,
            ci_high=mean_difference,
            standard_error=0.0,
            confidence_level=float(confidence_level),
            n_resamples=0,
            method="analytical_welch_t",
        )
    df_numerator = (condition_component + reference_component) ** 2
    df_denominator = (
        condition_component**2 / (condition_values.size - 1)
        + reference_component**2 / (reference_values.size - 1)
    )
    degrees_of_freedom = df_numerator / df_denominator
    alpha = 1.0 - confidence_level
    t_quantile = float(stats.t.ppf(1.0 - alpha / 2.0, degrees_of_freedom))
    margin = t_quantile * standard_error
    return BootstrapConfidenceInterval(
        statistic=mean_difference,
        ci_low=mean_difference - margin,
        ci_high=mean_difference + margin,
        standard_error=standard_error,
        confidence_level=float(confidence_level),
        n_resamples=0,
        method="analytical_welch_t",
    )


def _mean_difference(condition_values: np.ndarray, reference_values: np.ndarray) -> float:
    return float(np.mean(condition_values) - np.mean(reference_values))


def _vectorized_mean_difference(
    condition_values: np.ndarray,
    reference_values: np.ndarray,
    *,
    axis: int,
) -> np.ndarray:
    return np.mean(condition_values, axis=axis) - np.mean(reference_values, axis=axis)


def _validate_n_resamples(n_resamples: int) -> None:
    if not isinstance(n_resamples, int):
        raise TypeError("n_resamples must be an integer")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
