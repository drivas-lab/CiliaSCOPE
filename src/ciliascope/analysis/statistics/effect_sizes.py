"""Effect-size estimates for cohort-level condition comparisons.

Hedges' g is the bias-corrected standardized mean difference; Cliff's delta is
the rank-based dominance effect size, with its confidence interval computed
the way the R package asht 1.0.3 (``wmwTestAsymptotic`` in ``wmwTest.R``)
computes the interval for the Mann-Whitney parameter, by Newcombe's Method 5.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from scipy import optimize, stats

from ciliascope.analysis.statistics._common import _validate_confidence_level


@dataclass(frozen=True)
class HedgesGResult:
    """Hedges' g for x minus y, with pooled sample SD and exact gamma correction."""

    n_x: int
    n_y: int
    mean_x: float
    mean_y: float
    mean_difference: float
    pooled_standard_deviation: float
    cohens_d: float
    correction: float
    hedges_g: float


@dataclass(frozen=True)
class CliffsDeltaResult:
    """Cliff's delta is positive when x dominates y. The opposite orientation applies to
    phi = P(X < Y) + ½ P(X = Y).
    """

    n_x: int
    n_y: int
    n_greater: int
    n_less: int
    n_ties: int
    mann_whitney_phi: float
    phi_ci_low: float
    phi_ci_high: float
    delta: float
    ci_low: float
    ci_high: float
    confidence_level: float


def hedges_g(x: Sequence[float], y: Sequence[float]) -> HedgesGResult:
    """Compute Hedges' g for x minus y with the exact gamma correction. Each group needs
    two finite values and pooled variance must be positive.
    """

    x_values = _finite_values(x, name="x")
    y_values = _finite_values(y, name="y")
    if len(x_values) < 2 or len(y_values) < 2:
        raise ValueError("Hedges' g requires at least two values per group")
    mean_x = math.fsum(x_values) / len(x_values)
    mean_y = math.fsum(y_values) / len(y_values)
    variance_x = _sample_variance(x_values, mean_x)
    variance_y = _sample_variance(y_values, mean_y)
    df = len(x_values) + len(y_values) - 2
    pooled_variance = (
        ((len(x_values) - 1) * variance_x + (len(y_values) - 1) * variance_y)
        / df
    )
    if pooled_variance <= 0.0:
        raise ValueError("pooled standard deviation must be positive")
    pooled_sd = math.sqrt(pooled_variance)
    mean_difference = mean_x - mean_y
    cohens_d = mean_difference / pooled_sd
    correction = _hedges_correction(df)
    return HedgesGResult(
        n_x=len(x_values),
        n_y=len(y_values),
        mean_x=mean_x,
        mean_y=mean_y,
        mean_difference=mean_difference,
        pooled_standard_deviation=pooled_sd,
        cohens_d=cohens_d,
        correction=correction,
        hedges_g=correction * cohens_d,
    )


def cliffs_delta(
    x: Sequence[float],
    y: Sequence[float],
    *,
    confidence_level: float = 0.95,
    continuity_correction: bool = False,
    remove_tie_adjustment: bool = True,
) -> CliffsDeltaResult:
    """Estimate Cliff's delta with a two-sided Newcombe Method 5 interval. Transform the
    bounds for phi by 1 − 2φ, reversing their order.

    Use the LAPH variance from R asht 1.0.3 wmwTestAsymptotic (wmwTest.R). Unlike
    asht, both continuity and tie adjustments default to off. With tie adjustment,
    all ties give the full interval [−1, 1]. Unbracketed roots use the endpoints of
    [1e−8, 1 − 1e−8], with exact outer limits for complete separation.
    """

    x_values = _finite_values(x, name="x")
    y_values = _finite_values(y, name="y")
    if not x_values or not y_values:
        raise ValueError("Cliff's delta requires non-empty groups")
    _validate_confidence_level(confidence_level)
    n_greater, n_less, n_ties = _pairwise_counts(x_values, y_values)
    n_pairs = len(x_values) * len(y_values)
    phi = (n_less + 0.5 * n_ties) / n_pairs
    phi_ci_low, phi_ci_high = _newcombe_method5_phi_ci(
        phi,
        x_values=x_values,
        y_values=y_values,
        confidence_level=confidence_level,
        continuity_correction=continuity_correction,
        remove_tie_adjustment=remove_tie_adjustment,
    )
    delta = (n_greater - n_less) / n_pairs
    ci_low = 1.0 - 2.0 * phi_ci_high
    ci_high = 1.0 - 2.0 * phi_ci_low
    return CliffsDeltaResult(
        n_x=len(x_values),
        n_y=len(y_values),
        n_greater=n_greater,
        n_less=n_less,
        n_ties=n_ties,
        mann_whitney_phi=phi,
        phi_ci_low=phi_ci_low,
        phi_ci_high=phi_ci_high,
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
    )


def _finite_values(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    output = tuple(float(value) for value in values)
    for value in output:
        if not math.isfinite(value):
            raise ValueError(f"{name} values must be finite")
    return output


def _sample_variance(values: tuple[float, ...], mean: float) -> float:
    return math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _hedges_correction(df: int) -> float:
    """Return ``J(df) = Γ(df/2) / (sqrt(df/2) · Γ((df - 1)/2))`` via log-gamma."""
    log_correction = (
        math.lgamma(df / 2.0)
        - 0.5 * math.log(df / 2.0)
        - math.lgamma((df - 1.0) / 2.0)
    )
    return math.exp(log_correction)


def _pairwise_counts(
    x_values: tuple[float, ...],
    y_values: tuple[float, ...],
) -> tuple[int, int, int]:
    """Count ``(x, y)`` pairs with ``x > y``, ``x < y`` and ``x == y`` by bisection."""
    y_sorted = sorted(y_values)
    n_greater = 0
    n_less = 0
    n_ties = 0
    for value in x_values:
        lower = bisect.bisect_left(y_sorted, value)
        upper = bisect.bisect_right(y_sorted, value)
        n_greater += lower
        n_ties += upper - lower
        n_less += len(y_sorted) - upper
    return n_greater, n_less, n_ties


def _newcombe_method5_phi_ci(
    phi: float,
    *,
    x_values: tuple[float, ...],
    y_values: tuple[float, ...],
    confidence_level: float,
    continuity_correction: bool,
    remove_tie_adjustment: bool,
    epsilon: float = 1e-8,
) -> tuple[float, float]:
    n_x = float(len(x_values))
    n_y = float(len(y_values))
    tie_factor = 1.0 if remove_tie_adjustment else _tie_factor(x_values, y_values)
    if tie_factor == 0.0:
        return (0.0, 1.0)
    correction_less = 0.0
    correction_greater = 0.0
    if continuity_correction:
        correction_less = -0.5 / (n_x * n_y)
        correction_greater = 0.5 / (n_x * n_y)
    alpha = 1.0 - confidence_level
    z_lower_limit = stats.norm.ppf(1.0 - alpha / 2.0)
    z_upper_limit = stats.norm.ppf(alpha / 2.0)
    lower = 0.0 if phi == 0.0 else _newcombe_phi_root(
        phi,
        zq=z_lower_limit,
        correction=correction_greater,
        n_x=n_x,
        n_y=n_y,
        tie_factor=tie_factor,
        epsilon=epsilon,
    )
    upper = 1.0 if phi == 1.0 else _newcombe_phi_root(
        phi,
        zq=z_upper_limit,
        correction=correction_less,
        n_x=n_x,
        n_y=n_y,
        tie_factor=tie_factor,
        epsilon=epsilon,
    )
    return (lower, upper)


def _newcombe_phi_root(
    phi_observed: float,
    *,
    zq: float,
    correction: float,
    n_x: float,
    n_y: float,
    tie_factor: float,
    epsilon: float,
) -> float:
    def wfunc(phi_null: float) -> float:
        return (
            (phi_observed - phi_null - correction)
            / math.sqrt(_newcombe_laph_variance(phi_null, n_x, n_y, tie_factor))
            - zq
        )

    phi_min = epsilon
    phi_max = 1.0 - epsilon
    f_lower = wfunc(phi_min)
    if f_lower <= 0.0:
        return phi_min
    f_upper = wfunc(phi_max)
    if f_upper >= 0.0:
        return phi_max
    return float(
        optimize.brentq(
            wfunc,
            phi_min,
            phi_max,
            xtol=epsilon,
            rtol=epsilon,
        )
    )


def _newcombe_laph_variance(
    phi: float,
    n_x: float,
    n_y: float,
    tie_factor: float,
) -> float:
    return (
        tie_factor
        * (phi * (1.0 - phi) / (n_y * n_x))
        * (
            1.0
            + ((n_y + n_x - 2.0) / 2.0)
            * (((1.0 - phi) / (2.0 - phi)) + (phi / (1.0 + phi)))
        )
    )


def _tie_factor(
    x_values: tuple[float, ...],
    y_values: tuple[float, ...],
) -> float:
    counts = Counter((*x_values, *y_values))
    n = len(x_values) + len(y_values)
    adjustment = math.fsum(count**3 - count for count in counts.values())
    return 1.0 - adjustment / (n * (n + 1) * (n - 1))
