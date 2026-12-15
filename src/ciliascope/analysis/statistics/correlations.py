"""Correlation statistics for cohort-level analyses."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ciliascope.analysis.statistics._common import _require_variation
from ciliascope.contracts.validators import require_text

CorrelationMethod = Literal["pearson", "spearman", "partial_pearson"]


@dataclass(frozen=True)
class CorrelationResult:
    """Correlation and unadjusted two-sided p-value, with any controls named."""

    property_x: str
    property_y: str
    method: CorrelationMethod
    control_property_names: tuple[str, ...]
    n_observations: int
    degrees_of_freedom: float
    statistic_name: str
    statistic: float
    p_value: float
    reference_api: str


def pearson_correlation(
    property_x: str,
    property_y: str,
    x: Sequence[float],
    y: Sequence[float],
) -> CorrelationResult:
    """Two-sided Pearson correlation for at least three finite pairs with variation in
    both variables.
    """

    x_array, y_array = _paired_finite_arrays(x, y)
    _require_variation(x_array, property_x)
    _require_variation(y_array, property_y)
    result = stats.pearsonr(x_array, y_array)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    _require_finite_outputs(statistic, p_value, "Pearson correlation")
    return CorrelationResult(
        property_x=require_text(property_x, "property_x"),
        property_y=require_text(property_y, "property_y"),
        method="pearson",
        control_property_names=(),
        n_observations=int(x_array.size),
        degrees_of_freedom=float(x_array.size - 2),
        statistic_name="r",
        statistic=statistic,
        p_value=p_value,
        reference_api="scipy.stats.pearsonr",
    )


def spearman_correlation(
    property_x: str,
    property_y: str,
    x: Sequence[float],
    y: Sequence[float],
) -> CorrelationResult:
    """Two-sided Spearman correlation with average ranks for ties. The same sample
    restrictions apply as for Pearson.
    """

    x_array, y_array = _paired_finite_arrays(x, y)
    _require_variation(x_array, property_x)
    _require_variation(y_array, property_y)
    result = stats.spearmanr(x_array, y_array)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    _require_finite_outputs(statistic, p_value, "Spearman correlation")
    return CorrelationResult(
        property_x=require_text(property_x, "property_x"),
        property_y=require_text(property_y, "property_y"),
        method="spearman",
        control_property_names=(),
        n_observations=int(x_array.size),
        degrees_of_freedom=float(x_array.size - 2),
        statistic_name="rho",
        statistic=statistic,
        p_value=p_value,
        reference_api="scipy.stats.spearmanr",
    )


def partial_pearson_correlation(
    property_x: str,
    property_y: str,
    x: Sequence[float],
    y: Sequence[float],
    controls: Sequence[float] | Sequence[Sequence[float]] | NDArray[np.float64],
    *,
    control_property_names: Sequence[str],
) -> CorrelationResult:
    """Correlate residuals from separate OLS fits with an intercept and one row of
    controls per observation. The two-sided t test uses n − k − 2 degrees of freedom
    for k controls. Reject rank-deficient designs and outcomes explained exactly by
    the controls.
    """

    x_array, y_array = _paired_finite_arrays(x, y)
    _require_variation(x_array, property_x)
    _require_variation(y_array, property_y)
    control_matrix = _control_matrix(controls, n_observations=x_array.size)
    names = tuple(require_text(name, "control_property_names") for name in control_property_names)
    if len(names) != control_matrix.shape[1]:
        raise ValueError("control_property_names must match the number of control columns")
    design = np.column_stack([np.ones(x_array.size, dtype=float), control_matrix])
    _require_full_column_rank(design)
    _require_independent_variation(design, x_array, property_x)
    _require_independent_variation(design, y_array, property_y)
    df = float(x_array.size - design.shape[1] - 1)
    if df <= 0.0:
        raise ValueError("partial correlation requires positive residual degrees of freedom")
    residual_x = _least_squares_residuals(design, x_array)
    residual_y = _least_squares_residuals(design, y_array)
    _require_variation(residual_x, f"{property_x} residuals")
    _require_variation(residual_y, f"{property_y} residuals")
    r = float(stats.pearsonr(residual_x, residual_y).statistic)
    if not math.isfinite(r):
        raise ValueError("partial correlation statistic must be finite")
    if abs(r) >= 1.0:
        t_statistic = math.copysign(math.inf, r)
        p_value = 0.0
    else:
        t_statistic = r * math.sqrt(df / (1.0 - r * r))
        p_value = float(2.0 * stats.t.sf(abs(t_statistic), df))
    _require_finite_outputs(r, p_value, "partial Pearson correlation")
    return CorrelationResult(
        property_x=require_text(property_x, "property_x"),
        property_y=require_text(property_y, "property_y"),
        method="partial_pearson",
        control_property_names=names,
        n_observations=int(x_array.size),
        degrees_of_freedom=df,
        statistic_name="partial_r",
        statistic=r,
        p_value=p_value,
        reference_api="statsmodels.regression.linear_model.OLS",
    )


def _paired_finite_arrays(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.ndim != 1 or y_array.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x_array.size != y_array.size:
        raise ValueError("x and y must have the same length")
    if x_array.size < 3:
        raise ValueError("correlation requires at least three observations")
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("x and y values must be finite")
    return x_array, y_array


def _control_matrix(
    controls: Sequence[float] | Sequence[Sequence[float]] | NDArray[np.float64],
    *,
    n_observations: int,
) -> NDArray[np.float64]:
    matrix = np.asarray(controls, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("controls must be one- or two-dimensional")
    if matrix.shape[0] != n_observations:
        raise ValueError("controls must have the same length as x and y")
    if matrix.shape[1] == 0:
        raise ValueError("partial correlation requires at least one control")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("control values must be finite")
    return matrix


def _least_squares_residuals(
    design: NDArray[np.float64],
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def _require_full_column_rank(design: NDArray[np.float64]) -> None:
    rank = np.linalg.matrix_rank(design)
    if rank != design.shape[1]:
        raise ValueError("partial-correlation design must have full column rank")


def _require_independent_variation(
    design: NDArray[np.float64],
    values: NDArray[np.float64],
    name: str,
) -> None:
    rank = np.linalg.matrix_rank(design)
    augmented_rank = np.linalg.matrix_rank(np.column_stack([design, values]))
    if augmented_rank == rank:
        raise ValueError(f"{name} values must have independent variation beyond controls")


def _require_finite_outputs(statistic: float, p_value: float, label: str) -> None:
    if not math.isfinite(statistic) or not math.isfinite(p_value):
        raise ValueError(f"{label} produced non-finite output")
