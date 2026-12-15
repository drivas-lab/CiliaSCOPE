"""Failure messages of the Whittaker-Henderson smoother and the curvature,
length and tangent estimators built on it.

Each factory below returns a ``ValueError`` with a fixed message, so a caller
can tell the failure modes apart by text: wrong column count, too few points
for split-half cross-validation, a failed solve, a non-finite input
coordinate, a non-finite curvature, a smoothed path that collapsed to a
stationary point, and a path that is not uniformly resampled. A negative
noise floor is refused by the tangent estimator itself.
"""

from __future__ import annotations


def scientific(value: float, precision: int) -> str:
    """Scientific notation without exponent padding or ``+``.

    Parameters
    ----------
    value : float
        Value to format.
    precision : int
        Digits after the decimal point of the mantissa.

    Returns
    -------
    str
        For example ``3.710e-1`` or ``1.000e0``.
    """
    mantissa, exponent = f"{value:.{precision}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def wrong_column_count(cols: int) -> ValueError:
    """Error for a path without exactly two columns.

    Parameters
    ----------
    cols : int
        Column count received.

    Returns
    -------
    ValueError
    """
    return ValueError(f"path must have exactly 2 columns, got {cols}")


def too_few_points(n: int, min_required: int) -> ValueError:
    """Error for a path too short for split-half cross-validation.

    Parameters
    ----------
    n : int
        Points received.
    min_required : int
        Minimum point count.

    Returns
    -------
    ValueError
    """
    return ValueError(f"input length {n} < minimum {min_required} for split-half CV")


def smoother_failed(message: str) -> ValueError:
    """Error for a failed smoother solve.

    Parameters
    ----------
    message : str
        The solver's own message.

    Returns
    -------
    ValueError
    """
    return ValueError(f"smoother error: {message}")


def non_finite_input(index: int) -> ValueError:
    """Error for a non-finite input coordinate.

    Parameters
    ----------
    index : int
        Index of the first offending point.

    Returns
    -------
    ValueError
    """
    return ValueError(f"non-finite input coordinate at index {index}")


def non_finite_curvature(index: int) -> ValueError:
    """Error for a non-finite curvature sample.

    Parameters
    ----------
    index : int
        Index of the first offending sample.

    Returns
    -------
    ValueError
    """
    return ValueError(f"non-finite curvature at index {index}")


def stationary_path(index: int) -> ValueError:
    """Error for a smoothed path that is stationary at an interior point.

    Parameters
    ----------
    index : int
        Interior index where the path is stationary.

    Returns
    -------
    ValueError
    """
    return ValueError(f"smoothed path is stationary at interior index {index}")


def non_uniform_input(relative_spread: float, tolerance: float, n_segments: int) -> ValueError:
    """Error for a path that is not uniformly resampled.

    Parameters
    ----------
    relative_spread : float
        Measured relative segment-length spread.
    tolerance : float
        Largest accepted spread.
    n_segments : int
        Number of segments measured.

    Returns
    -------
    ValueError
        The message tells the caller to run ``resample_uniform`` first.
    """
    return ValueError(
        "input path is not uniformly resampled: relative segment-length spread "
        f"{scientific(relative_spread, 3)} exceeds tolerance {scientific(tolerance, 3)} over "
        f"{n_segments} segments. Run resample_uniform on the path before "
        "calling curvature_whittaker."
    )
