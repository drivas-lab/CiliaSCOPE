"""An arclength paired with the endpoint chord of the same curve, and the
straightness ratio formed from the two.

Straightness is the ratio of endpoint chord to arclength, and pairing the two
here is what keeps that ratio meaningful. Each length estimator measures
arclength on its own representation of the path (raw rasterized polyline,
smoothed polyline, or fitted cubic B-spline), so the chord has to come from
that same representation. A raw-path chord against a B-spline arclength can
exceed 1 on a near-straight cilium, because the least-squares fit does not
interpolate the endpoints.

Taken from one curve, ``chord <= arclength`` is a theorem and not a clamp:
the triangle inequality for a polyline, and ``|int g'(u) du| <= int |g'(u)| du``
for the spline. Straightness is left uncensored so that an estimator pairing
two different curves reports a ratio above 1 rather than a silent perfectly
straight cilium. On an exactly straight path the spline estimator can land
one ulp above 1, since its arclength comes from quadrature and its chord from
evaluating the spline.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.geometry import euclidean
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um


def endpoint_chord_px(path: np.ndarray) -> float:
    """Straight-line distance in pixels from a polyline's first vertex to its last.

    Parameters
    ----------
    path : numpy.ndarray
        ``(N, 2)`` polyline in pixels; the caller has already established
        that it has at least two rows and two columns.

    Returns
    -------
    float
        Endpoint chord in pixels.
    """
    last = path.shape[0] - 1
    return euclidean(
        float(path[last, 0]) - float(path[0, 0]), float(path[last, 1]) - float(path[0, 1])
    )


def straightness(arclength_um: float, endpoint_chord_um: float) -> float | None:
    """End-to-end distance divided by arclength, dimensionless.

    Parameters
    ----------
    arclength_um : float
        Arclength in micrometres.
    endpoint_chord_um : float
        Endpoint chord of the same curve in micrometres.

    Returns
    -------
    float or None
        1 for a perfectly straight path, falling toward 0 as the path
        doubles back on itself. ``None`` when the arclength is not a
        positive finite number, which leaves the ratio undefined rather than
        infinite, or when the ratio is not finite. Each estimator rejects
        such paths upstream, so this guards the arithmetic rather than an
        expected outcome.
    """
    if not math.isfinite(arclength_um) or arclength_um <= 0.0:
        return None
    ratio = endpoint_chord_um / arclength_um
    return ratio if math.isfinite(ratio) else None


def length_scalars(arclength_um: float, endpoint_chord_um: float) -> dict:
    """The two scalar columns of the length quantity from one curve's arclength and chord.

    Parameters
    ----------
    arclength_um : float
        Arclength in micrometres.
    endpoint_chord_um : float
        Endpoint chord of the same curve in micrometres.

    Returns
    -------
    dict
        ``{"length_um", "straightness_dimensionless"}``. The chord is not
        itself a column: it exists to form the straightness ratio, and
        reporting it separately would invite pairing it with an arclength
        from a different estimator.

    Raises
    ------
    ValueError
        When straightness is undefined.
    """
    ratio = straightness(arclength_um, endpoint_chord_um)
    if ratio is None:
        raise ValueError("arclength is not a positive finite number, so straightness is undefined")
    return {"length_um": float(arclength_um), "straightness_dimensionless": ratio}


def length_px_to_um(value_px: float, pixel_size_um: float) -> float:
    """A length in pixels converted to micrometres, failing closed on a non-length.

    Parameters
    ----------
    value_px : float
        Length in pixels; finite and non-negative.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    float
        Length in micrometres.

    Raises
    ------
    ValueError
        On an invalid length or pixel size, or a non-finite converted value.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    if not math.isfinite(value_px) or value_px < 0.0:
        raise ValueError("value_px must be a finite non-negative length")
    value_um = px_to_um(value_px, pixel_size_um)
    if not math.isfinite(value_um):
        raise ValueError("length in micrometres is not a finite number")
    return value_um
