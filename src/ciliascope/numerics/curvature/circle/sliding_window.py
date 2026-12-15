"""Pointwise curvature along a centerline from AMLE circle fits over a sliding
window of consecutive path points."""

from __future__ import annotations

import math
import operator

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.curvature.circle import status
from ciliascope.numerics.curvature.circle.amle import coordinate_columns, fit_amle_parameters
from ciliascope.numerics.units import per_px_to_per_um, validate_pixel_size_um

MIN_WINDOW_SIZE: int = 5
"""Smallest window: the AMLE noise-variance estimator divides by ``n - 3``,
so fewer than 5 points leave fewer than 2 degrees of freedom."""


@cached_njit
def _sliding_curvatures_per_px(x, y, window_size: int):
    n = x.shape[0]
    n_windows = n - window_size + 1
    out = np.empty(n_windows)
    for j in range(n_windows):
        _, _, r, _, code = fit_amle_parameters(x[j : j + window_size], y[j : j + window_size])
        if code != status.OK:
            return out, code
        kappa_per_px = 1.0 / r
        if not math.isfinite(kappa_per_px):
            return out, status.INVALID_RADIUS
        out[j] = kappa_per_px
    return out, status.OK


def curvature_amle_sliding(path, pixel_size_um: float, window_size: int) -> np.ndarray:
    """Sliding-window AMLE curvature in 1/um along a centerline, one value per window centre.

    For each contiguous window of ``window_size`` consecutive path points,
    fits an AMLE osculating circle (Taubin, then geometric MLE, then the
    bias correction of [1]_, Eq. 4.1) and emits ``1 / R`` converted to
    1/um.

    Parameters
    ----------
    path
        ``(N, 2)`` centerline in pixels. The columns may be ``(row, col)``
        or ``(x, y)``: the fit is rotation- and translation-invariant.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    window_size : int
        Points per window, an integer with ``5 <= window_size <= N``.

    Returns
    -------
    numpy.ndarray
        Curvature in 1/um, length ``N - window_size + 1``. The window at
        output index ``j`` spans path indices ``[j, j + window_size)`` and
        corresponds to the path-centre index ``j + window_size // 2``. Path
        ends are trimmed (no reflection padding), so every output is a fully
        determined osculating fit. The fitted radius is always positive, so
        every value is positive; direction-sensitive analysis recovers
        orientation from the path itself, not from the sign of this output.

    Raises
    ------
    TypeError
        If ``window_size`` is not an integer, or is a bool.
    ValueError
        On a non-positive or non-finite pixel size, a path that is not
        ``(N, 2)``, ``window_size < 5`` or ``> N`` (fewer than 5 points), a
        non-finite coordinate, or the first window whose fit fails
        (collinear points, an unconverged MLE, an ill-conditioned
        correction, a non-positive radius). A single failure usually means
        the window size is wrong for the path's curvature, a property of the
        whole call, so no partial result is returned.

    Notes
    -----
    The windowed fit is ill-posed once the window spans too small an arc for
    the curvature signal to clear the rasterization noise floor, which on
    the calibrated grid happens beyond about ``R = 40 px``; use the
    Whittaker-Henderson curvature estimator there.

    References
    ----------
    cite-id: al-sharadqah-2014-amle
    .. [1] Al-Sharadqah 2014, EJS 8:2741-2778.
    """
    x, y = coordinate_columns(path, "path")
    pixel_size = validate_pixel_size_um(pixel_size_um)
    if isinstance(window_size, (bool, np.bool_)):
        raise TypeError("window_size must be an integer count, not bool")
    try:
        window_size = operator.index(window_size)
    except TypeError as exc:
        raise TypeError("window_size must be an integer count") from exc
    if window_size < 0:
        raise ValueError(f"window_size must be a non-negative integer, got {window_size}")
    if window_size < MIN_WINDOW_SIZE:
        raise status.error(status.INSUFFICIENT_POINTS)
    if x.shape[0] < window_size:
        raise status.error(status.INSUFFICIENT_POINTS)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise status.error(status.NON_FINITE_INPUT)
    out_per_px, code = _sliding_curvatures_per_px(x, y, window_size)
    if code != status.OK:
        raise status.error(code)
    out_per_um = per_px_to_per_um(out_per_px, pixel_size)
    if not np.all(np.isfinite(out_per_um)):
        raise status.error(status.INVALID_RADIUS)
    return out_per_um
