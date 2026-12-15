"""Visible circular-boundary coverage of a nucleus cut by the field of view.

A nucleus touching the image border is only partly observed. Its observed
boundary is fitted with the AMLE circle, giving the radius of the whole
nucleus and the angle of arc that was actually seen.

References
----------
cite-id: al-sharadqah-2014-amle
Al-Sharadqah 2014: the AMLE circle fit.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.curvature.circle.amle import measure_amle_circle_arc
from ciliascope.numerics.mask._validation import bool_mask
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um

MIN_BOUNDARY_SAMPLES: int = 5
"""Fewest observed boundary pixels an AMLE fit accepts (its noise-variance
estimate divides by ``n - 3``)."""

NOT_EDGE_TOUCHING = "not_edge_touching"
OK = "ok"
INSUFFICIENT_BOUNDARY = "insufficient_boundary"
FIT_FAILED = "fit_failed"


def _without_fit(status: str) -> dict:
    return {
        "status": status,
        "visible_arc_angle_deg": None,
        "visible_arc_fraction": None,
        "fitted_radius_px": None,
        "fitted_diameter_um": None,
    }


def observed_boundary_points(mask: np.ndarray) -> np.ndarray:
    """``(x, y)`` = ``(col, row)`` of the observed inner-boundary pixels of a mask, row-major.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.

    Returns
    -------
    numpy.ndarray
        ``(M, 2)`` float64 array of ``(col, row)`` coordinates of foreground
        pixels with at least one of their eight neighbours in the
        background. Pixels on the field-of-view border are left out: their
        neighbourhood is cut by the image edge, so they are not observed
        biological boundary. A mask with fewer than three rows or columns
        gives an empty array.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D.
    """
    mask = bool_mask(mask)
    rows, cols = mask.shape
    if rows < 3 or cols < 3:
        return np.empty((0, 2), dtype=np.float64)
    inner = mask[1:-1, 1:-1]
    all_foreground = np.ones_like(inner)
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            if d_row == 0 and d_col == 0:
                continue
            all_foreground &= mask[1 + d_row : rows - 1 + d_row, 1 + d_col : cols - 1 + d_col]
    rr, cc = np.nonzero(inner & ~all_foreground)
    return np.column_stack(((cc + 1).astype(np.float64), (rr + 1).astype(np.float64)))


def measure_nucleus_edge_arc(mask, pixel_size_um: float) -> dict:
    """Visible circular-boundary coverage of one finalized nucleus mask.

    The observed boundary (:func:`observed_boundary_points`) is fitted with
    the AMLE circle. The fit is descriptive geometry; no counting threshold
    enters.

    Parameters
    ----------
    mask
        2-D boolean nucleus mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    dict
        ``status``, ``visible_arc_angle_deg``, ``visible_arc_fraction``,
        ``fitted_radius_px`` and ``fitted_diameter_um``. ``status`` is
        ``"not_edge_touching"`` (no foreground pixel on the image border; the
        nucleus is fully observed), ``"insufficient_boundary"`` (fewer than
        :data:`MIN_BOUNDARY_SAMPLES` observed boundary pixels),
        ``"fit_failed"`` (the AMLE fit rejected the points) or ``"ok"``; the
        four values are ``None`` unless the status is ``"ok"``. The fraction
        is the arc angle over 360 degrees; the diameter is twice the fitted
        radius in micrometres.

    Raises
    ------
    TypeError
        Unless ``mask`` is a boolean array.
    ValueError
        Unless ``mask`` is 2-D; on a non-positive or non-finite pixel size,
        an empty extent, a mask with no foreground, or a non-finite diameter.
    """
    array = bool_mask(mask)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    rows, cols = array.shape
    if rows == 0 or cols == 0:
        raise ValueError("nucleus object mask must have non-zero row and column extent")
    if not array.any():
        raise ValueError("nucleus object mask must contain at least one foreground pixel")
    touches_edge = bool(
        array[0].any() or array[-1].any() or array[:, 0].any() or array[:, -1].any()
    )
    if not touches_edge:
        return _without_fit(NOT_EDGE_TOUCHING)

    points = observed_boundary_points(array)
    if points.shape[0] < MIN_BOUNDARY_SAMPLES:
        return _without_fit(INSUFFICIENT_BOUNDARY)
    x = np.ascontiguousarray(points[:, 0])
    y = np.ascontiguousarray(points[:, 1])
    try:
        fit = measure_amle_circle_arc(x, y)
    except ValueError:
        return _without_fit(FIT_FAILED)

    radius_px = fit["radius_px"]
    radius_um = px_to_um(radius_px, pixel_size)
    diameter_um = radius_um * 2.0
    if not (math.isfinite(radius_um) and math.isfinite(diameter_um)):
        raise ValueError("nucleus fitted-diameter unit conversion produced a non-finite value")
    arc_deg = fit["visible_arc_angle_deg"]
    return {
        "status": OK,
        "visible_arc_angle_deg": arc_deg,
        "visible_arc_fraction": arc_deg / 360.0,
        "fitted_radius_px": radius_px,
        "fitted_diameter_um": diameter_um,
    }
