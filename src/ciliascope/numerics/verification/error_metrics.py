"""Pointwise error metrics for curvature and derivative estimation.

:func:`pointwise_errors` computes ``{mean, max, RMS, L-inf}`` absolute *and*
relative error in one pass over an estimate vector paired with an
analytical-truth vector, so a failure message built from it
(:func:`format_pointwise_errors`) shows the error distribution rather than
one scalar.

Notes
-----
For ``estimate`` and ``truth`` of equal length ``n_total``, the per-point
absolute error is ``e_i = estimate_i - truth_i`` and the per-point relative
error is ``r_i = e_i / truth_i`` (defined only where ``truth_i != 0``).

=================  ==========================================
key                definition
=================  ==========================================
``abs_mean``       ``(1/n_total) sum |e_i|``
``abs_max_signed`` ``max_i e_i`` (signed)
``abs_rms``        ``sqrt((1/n_total) sum e_i^2)``
``abs_l_inf``      ``max_i |e_i|``
``rel_mean``       ``(1/n_relative) sum |r_i|``
``rel_max_signed`` ``max_i r_i`` (signed)
``rel_rms``        ``sqrt((1/n_relative) sum r_i^2)``
``rel_l_inf``      ``max_i |r_i|``
=================  ==========================================

``max_signed`` carries the direction of the worst deviation (positive: the
estimator over-estimated at its worst point); ``l_inf`` is the sign-blind
magnitude. They differ wherever the estimator errs only downward, so both
are reported.

Zero truth: relative error is skipped at points where ``truth_i == 0.0``
exactly, and ``n_relative`` counts the contributing points. If every truth
value is zero, the four ``rel_*`` values are NaN, so the undefined state
stays visible instead of reading as ``0.0``. Only an exact zero is skipped:
a tiny non-zero truth that the estimator misses by a large factor is a real
failure an ad-hoc threshold would hide; callers who need to exclude
near-zero points slice their inputs.

Non-finite inputs are refused with ``ValueError``: a non-finite estimator
output is itself a correctness failure the caller needs to see, not
something to launder into a metric.

The sums accumulate sequentially in input order, so results are
reproducible to the bit for a given input.
"""

from __future__ import annotations

import math

import numpy as np

_REJECTION_MESSAGE = (
    "pointwise_errors rejected the inputs: either the vectors are empty, "
    "have unequal lengths, or contain non-finite values"
)


def pointwise_errors(estimate, truth) -> dict:
    """Full pointwise error profile of ``estimate`` against ``truth``.

    Parameters
    ----------
    estimate
        One-dimensional sequence of estimated values, read as float64.
    truth
        One-dimensional sequence of analytical values, read as float64.

    Returns
    -------
    dict
        Keys ``n_total``, ``n_relative`` (ints), ``abs_mean``,
        ``abs_max_signed``, ``abs_rms``, ``abs_l_inf``, ``rel_mean``,
        ``rel_max_signed``, ``rel_rms``, ``rel_l_inf`` (floats), following
        the definitions and zero-truth policy in the module docstring.

    Raises
    ------
    ValueError
        If either input is not one-dimensional, the inputs are empty, of
        unequal length, or contain NaN or infinity, or their error
        arithmetic overflows.
    """
    estimate_values = np.asarray(estimate, dtype=np.float64)
    truth_values = np.asarray(truth, dtype=np.float64)
    if estimate_values.ndim != 1 or truth_values.ndim != 1:
        raise ValueError(
            "pointwise_errors expects one-dimensional arrays, got shapes "
            f"{estimate_values.shape} and {truth_values.shape}"
        )
    n_total = estimate_values.shape[0]
    if n_total != truth_values.shape[0] or n_total == 0:
        raise ValueError(_REJECTION_MESSAGE)
    # Validation is a separate first pass so no accumulator ever touches a
    # non-finite value.
    if not (np.isfinite(estimate_values).all() and np.isfinite(truth_values).all()):
        raise ValueError(_REJECTION_MESSAGE)

    abs_sum_mag = 0.0
    abs_sum_sq = 0.0
    abs_max_signed = -math.inf
    abs_l_inf = 0.0
    rel_sum_mag = 0.0
    rel_sum_sq = 0.0
    rel_max_signed = -math.inf
    rel_l_inf = 0.0
    n_relative = 0

    for estimate_i, truth_i in zip(estimate_values.tolist(), truth_values.tolist()):
        e = estimate_i - truth_i
        e_mag = abs(e)
        abs_sum_mag += e_mag
        abs_sum_sq += e * e
        if e > abs_max_signed:
            abs_max_signed = e
        if e_mag > abs_l_inf:
            abs_l_inf = e_mag
        if truth_i != 0.0:
            r = e / truth_i
            r_mag = abs(r)
            rel_sum_mag += r_mag
            rel_sum_sq += r * r
            if r > rel_max_signed:
                rel_max_signed = r
            if r_mag > rel_l_inf:
                rel_l_inf = r_mag
            n_relative += 1

    if not all(math.isfinite(value) for value in (
        abs_sum_mag, abs_sum_sq, abs_max_signed, abs_l_inf,
        rel_sum_mag, rel_sum_sq,
    )) or (n_relative and not (
        math.isfinite(rel_max_signed) and math.isfinite(rel_l_inf)
    )):
        raise ValueError("estimate and truth error arithmetic produced a non-finite value")

    n_total_f = float(n_total)
    if n_relative > 0:
        n_relative_f = float(n_relative)
        rel_mean = rel_sum_mag / n_relative_f
        rel_rms = math.sqrt(rel_sum_sq / n_relative_f)
    else:
        rel_mean = rel_max_signed = rel_rms = rel_l_inf = math.nan

    return {
        "n_total": n_total,
        "n_relative": n_relative,
        "abs_mean": abs_sum_mag / n_total_f,
        "abs_max_signed": abs_max_signed,
        "abs_rms": math.sqrt(abs_sum_sq / n_total_f),
        "abs_l_inf": abs_l_inf,
        "rel_mean": rel_mean,
        "rel_max_signed": rel_max_signed,
        "rel_rms": rel_rms,
        "rel_l_inf": rel_l_inf,
    }


def format_pointwise_errors(metrics: dict) -> str:
    """One-line rendering of a :func:`pointwise_errors` result for assertion messages.

    Parameters
    ----------
    metrics : dict
        A :func:`pointwise_errors` result.

    Returns
    -------
    str
        The counts, then the four absolute metrics, then the four relative
        ones.
    """
    return (
        f"PointwiseErrorMetrics {{ n_total={metrics['n_total']}, "
        f"n_relative={metrics['n_relative']}, "
        f"abs: mean={metrics['abs_mean']:.6e} max_signed={metrics['abs_max_signed']:+.6e} "
        f"rms={metrics['abs_rms']:.6e} l_inf={metrics['abs_l_inf']:.6e}, "
        f"rel: mean={metrics['rel_mean']:.6e} max_signed={metrics['rel_max_signed']:+.6e} "
        f"rms={metrics['rel_rms']:.6e} l_inf={metrics['rel_l_inf']:.6e} }}"
    )
