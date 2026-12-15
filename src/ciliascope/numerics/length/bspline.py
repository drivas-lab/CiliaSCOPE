"""B-spline arclength estimator.

Fits a cubic parametric B-spline to the rasterized path under the
Reinsch-Dierckx smoothing criterion and integrates ``|g'(u)|`` over each
knot span by order-10 Gauss-Legendre quadrature
(:mod:`~ciliascope.numerics.length.quadrature`). The spline primitives are
checked against ``scipy.interpolate.BSpline`` and the fixed-knot fit and
search against ``scipy.interpolate.make_lsq_spline``.

:func:`length_bspline_tip_to_tip` also reports the tip-to-tip length: the
fitted curve extended at each end along its own end tangent to the edge of
the mask the path was traced from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ciliascope.numerics.bspline.fitpack import evaluate_curve_component
from ciliascope.numerics.bspline.open_spline import ParametricSplineFit, fit_parametric_spline
from ciliascope.numerics.geometry import euclidean, euclidean_sq
from ciliascope.numerics.geometry.path import (
    as_path_array,
    first_non_finite_row,
    total_chord_length_unchecked,
)
from ciliascope.numerics.length.boundary_extension import ray_exit_distance_px
from ciliascope.numerics.length.chord import length_px_to_um, length_scalars
from ciliascope.numerics.length.quadrature import gl10_nodes_on_span, gl10_sum_on_span
from ciliascope.numerics.units import validate_pixel_size_um

SIGMA_QUANTIZATION = 0.2886751345948129
"""Per-coordinate standard deviation of round-to-nearest quantization noise on
an integer pixel grid, in pixels. Each coordinate is rounded independently;
the rounding error is uniform on ``[-0.5, 0.5]`` with variance ``1/12``, so
the SD is ``sqrt(1/12)``, the same constant the B-spline curvature estimator
uses. Source:

cite-id: dierckx-1993-eq552-smoothing-factor
Dierckx 1993 Sec. 6.3, Eq. 6.47."""

MIN_PATH_LENGTH = 4
"""A cubic B-spline needs at least ``degree + 1 = 4`` control points. The
separate chord-length guard handles coincident points."""

_SPLINE_DEGREE = 3


def _unique_spans(knots: np.ndarray) -> list[tuple[float, float]]:
    """Consecutive distinct knot pairs ``(a, b)``; repeated end knots give no span."""
    values = knots.tolist()
    return [(a, b) for a, b in zip(values[:-1], values[1:]) if a < b]


def length_bspline_with_endpoint_chord(path, pixel_size_um: float) -> tuple[float, float]:
    """B-spline arclength and the fitted spline's endpoint chord, both in micrometres.

    Parameters
    ----------
    path
        Rasterized ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.

    Returns
    -------
    arclength_um : float
        Arclength of the fitted spline.
    chord_um : float
        Straight-line distance between the fitted spline's own endpoints
        ``g(u_first)`` and ``g(u_last)``, not the raw path's.

    Raises
    ------
    ValueError
        On a non-positive or non-finite pixel size, a wrong column count, an
        empty or one-point path, fewer than four points, a non-finite
        coordinate, a total chord under one pixel (no well-posed tangent
        field), a failed fit, or a non-finite result.

    Notes
    -----
    The smoothing budget is ``S = 2 m sigma_q^2 = m / 6`` square pixels,
    with ``sigma_q = sqrt(1/12)`` px the quantization standard deviation
    (Sec. 6.3, Eq. 6.47 of [1]_, with two dimensions). The fitted cubic is
    differentiated analytically and ``|g'(u)|`` integrated by order-10
    Gauss-Legendre quadrature on each knot span separately, which avoids the
    accuracy loss of a single quadrature across knot discontinuities.

    The least-squares fit does not interpolate its data, so its endpoints
    sit off the raw endpoints; a raw chord against the spline arclength can
    exceed it on a nearly straight cilium and report a straightness above 1,
    which is why the chord is taken on the spline.

    References
    ----------
    cite-id: dierckx-1993-eq552-smoothing-factor
    .. [1] Dierckx 1993, Curve and Surface Fitting with Splines.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    fit, spans, total_len_px = _fit_and_arclength_px(path)
    return _arclength_and_chord_um(fit, spans, total_len_px, pixel_size_um)


def _arclength_and_chord_um(
    fit: ParametricSplineFit,
    spans: list[tuple[float, float]],
    total_len_px: float,
    pixel_size_um: float,
) -> tuple[float, float]:
    """The fitted spline's arclength and endpoint chord, in micrometres."""
    ends = np.array([spans[0][0], spans[-1][1]], dtype=np.float64)
    x_ends = evaluate_curve_component(fit.knots, fit.coeffs_x, ends, _SPLINE_DEGREE, 0)
    y_ends = evaluate_curve_component(fit.knots, fit.coeffs_y, ends, _SPLINE_DEGREE, 0)
    chord_px = euclidean(
        float(x_ends[1]) - float(x_ends[0]), float(y_ends[1]) - float(y_ends[0])
    )

    arclength_um = length_px_to_um(float(total_len_px), pixel_size_um)
    chord_um = length_px_to_um(float(chord_px), pixel_size_um)
    return arclength_um, chord_um


def _fit_and_arclength_px(path) -> tuple[ParametricSplineFit, list[tuple[float, float]], float]:
    """The fitted spline of ``path``, its knot spans and its arclength in pixels.

    Raises ``ValueError`` on every path
    :func:`length_bspline_with_endpoint_chord` rejects other than by its
    pixel size.
    """
    array = as_path_array(path)
    if array.shape[1] != 2:
        raise ValueError(f"path must have exactly 2 columns, got {array.shape[1]}")
    n = array.shape[0]
    if n == 0:
        raise ValueError("path has zero rows")
    if n < 2:
        raise ValueError("bspline length requires at least two points")
    if n < MIN_PATH_LENGTH:
        raise ValueError(f"input length {n} < minimum {MIN_PATH_LENGTH} for cubic B-spline")
    row = first_non_finite_row(array)
    if row is not None:
        raise ValueError(f"path contains a non-finite coordinate at row {row}")
    if total_chord_length_unchecked(array) < 1.0:
        raise ValueError(
            "path is geometrically degenerate (total chord length below one pixel)"
        )

    rss_budget = 2.0 * float(n) * SIGMA_QUANTIZATION * SIGMA_QUANTIZATION
    fit = fit_parametric_spline(array, rss_budget)
    if fit is None:
        raise ValueError("parametric B-spline fit failed")
    spans = _unique_spans(fit.knots)
    if not spans:
        raise ValueError("parametric B-spline fit failed")

    # Every quadrature node of every span is evaluated in one call; each
    # value depends only on its own parameter, so batching does not change
    # any bit.
    nodes = np.concatenate([gl10_nodes_on_span(a, b) for a, b in spans])
    d_x = evaluate_curve_component(fit.knots, fit.coeffs_x, nodes, _SPLINE_DEGREE, 1)
    d_y = evaluate_curve_component(fit.knots, fit.coeffs_y, nodes, _SPLINE_DEGREE, 1)
    speed = np.sqrt(euclidean_sq(d_x, d_y))
    total_len_px = 0.0
    for index, (a, b) in enumerate(spans):
        total_len_px += gl10_sum_on_span(a, b, speed[10 * index : 10 * index + 10])
    return fit, spans, total_len_px


def length_bspline(path, pixel_size_um: float) -> dict:
    """Arclength of a rasterized ``(N, 2)`` ``(row, col)`` path by cubic B-spline quadrature.

    Parameters
    ----------
    path
        Rasterized ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.

    Returns
    -------
    dict
        ``{"length_um": float, "straightness_dimensionless": float}``;
        straightness is the fitted spline's endpoint chord over its
        arclength (:func:`length_bspline_with_endpoint_chord`).

    Raises
    ------
    ValueError
        On every input :func:`length_bspline_with_endpoint_chord` rejects.
    """
    array = as_path_array(path)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    arclength_um, chord_um = length_bspline_with_endpoint_chord(array, pixel_size)
    return length_scalars(arclength_um, chord_um)


@dataclass(frozen=True)
class EndExtension:
    """How far one end of the fitted centre line extends to the mask boundary.

    Attributes
    ----------
    start_rc : tuple[float, float]
        End of the fitted spline, ``(row, col)`` in pixels.
    direction_rc : tuple[float, float]
        Unit ``(row, col)`` direction there pointing out of the curve.
    extension_px : float
        Distance in pixels along that direction to where it leaves the mask.
    """

    start_rc: tuple[float, float]
    direction_rc: tuple[float, float]
    extension_px: float


def _outward_end_direction(
    fit: ParametricSplineFit, end_parameter: float, at_first_end: bool
) -> tuple[float, float]:
    """Unit ``(row, col)`` direction in which the fitted curve leaves through one end.

    This is the curve's limiting direction at the end, taken from the first
    derivative that does not vanish there. Near the end parameter ``u_e`` the
    curve is ``g(u_e) + g^(k)(u_e) h^k / k! + ...`` with ``k`` the order of
    that derivative and ``h = u - u_e``, which is positive inside the first
    end and negative inside the last. The curve therefore lies in direction
    ``sign(h)^k g^(k)(u_e)`` from its end, and the outward direction is the
    opposite: ``-g^(k)`` at the first end and ``(-1)^(k+1) g^(k)`` at the
    last. Usually ``k = 1`` and this is the end tangent; when the fit puts
    its first two control points on one spot the first derivative is exactly
    zero there and the second, or the third, gives the direction. Raises
    ``ValueError`` when all three vanish, since a cubic whose derivatives all
    vanish at an end does not leave it in any direction.
    """
    at = np.array([end_parameter], dtype=np.float64)
    for order in range(1, _SPLINE_DEGREE + 1):
        d_col = float(
            evaluate_curve_component(fit.knots, fit.coeffs_x, at, _SPLINE_DEGREE, order)[0]
        )
        d_row = float(
            evaluate_curve_component(fit.knots, fit.coeffs_y, at, _SPLINE_DEGREE, order)[0]
        )
        magnitude = euclidean(d_row, d_col)
        if not math.isfinite(magnitude):
            break
        if magnitude > 0.0:
            outward = -1.0 if at_first_end or order % 2 == 0 else 1.0
            return (outward * d_row / magnitude, outward * d_col / magnitude)
    raise ValueError(
        "the fitted centre line leaves one end in no direction, so it cannot be "
        "extended to the mask boundary"
    )


def _end_extensions(
    fit: ParametricSplineFit, spans: list[tuple[float, float]], centerline_mask
) -> tuple[EndExtension, EndExtension]:
    ends = np.array([spans[0][0], spans[-1][1]], dtype=np.float64)
    cols = evaluate_curve_component(fit.knots, fit.coeffs_x, ends, _SPLINE_DEGREE, 0)
    rows = evaluate_curve_component(fit.knots, fit.coeffs_y, ends, _SPLINE_DEGREE, 0)
    extensions = []
    for index in (0, 1):
        start = (float(rows[index]), float(cols[index]))
        direction = _outward_end_direction(fit, float(ends[index]), at_first_end=index == 0)
        extensions.append(
            EndExtension(
                start_rc=start,
                direction_rc=direction,
                extension_px=ray_exit_distance_px(start, direction, centerline_mask),
            )
        )
    return extensions[0], extensions[1]


def bspline_end_extensions(path, centerline_mask) -> tuple[EndExtension, EndExtension]:
    """The extension of each end of ``path``'s fitted spline to the edge of ``centerline_mask``.

    Parameters
    ----------
    path
        Rasterized ``(N, 2)`` ``(row, col)`` path in pixels.
    centerline_mask
        The 2-D mask the path was traced from, in the same pixel
        coordinates.

    Returns
    -------
    tuple of EndExtension
        The end at ``path[0]``, then the end at ``path[-1]``.

    Raises
    ------
    ValueError
        On every path :func:`length_bspline_with_endpoint_chord` rejects
        (other than by pixel size), on a fitted spline that leaves an end in
        no direction, and on a mask that is not 2-D.
    """
    fit, spans, _total_len_px = _fit_and_arclength_px(path)
    return _end_extensions(fit, spans, centerline_mask)


def length_bspline_tip_to_tip(path, pixel_size_um: float, centerline_mask) -> dict:
    """B-spline length of ``path`` and its tip-to-tip length within ``centerline_mask``.

    The skeleton a centre line is traced from stops short of the mask at each
    end, by about half the mask's width, because thinning erodes the ends as
    it erodes the sides. Each end of the fitted spline is therefore extended
    in a straight line along the spline's own tangent at that end, its
    analytic derivative at the end knot, until it leaves the mask; the
    tip-to-tip length is the spline's arclength plus both extensions.

    Parameters
    ----------
    path
        Rasterized ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.
    centerline_mask
        The mask the path was traced from, with the interior holes filled
        that the optics cannot resolve, so an extension is not stopped by
        such a hole.

    Returns
    -------
    dict
        The two scalars of :func:`length_bspline`, unchanged, and
        ``tip_to_tip_length_um``: the apparent 2-D length of the cilium from
        boundary to boundary of its mask.

    Raises
    ------
    ValueError
        On a non-positive or non-finite pixel size, on every path
        :func:`length_bspline_with_endpoint_chord` rejects, on a fitted
        spline that leaves an end in no direction, and on a mask that is not
        2-D.

    Notes
    -----
    The mask's boundary is its pixel edges
    (:mod:`~ciliascope.numerics.length.boundary_extension`): a ray leaves the
    mask where it enters a pixel outside it or leaves the frame. A cilium cut
    by the frame therefore reads its length to the frame edge, as its other
    lengths do. An end of the fitted spline that already lies outside the
    mask is not extended. Where the fit's first derivative vanishes at an
    end, the extension follows the curve's limiting direction there instead,
    from its first non-vanishing derivative.

    Only the length is extended. Curvature, widths, intensities and
    base-to-tip positions are read along the traced centre line itself.

    Both lengths are 2-D projected lengths, and both read the segmented mask,
    which the optical blur makes wider and longer than the cilium. Each
    extension stops within half a pixel diagonal of the boundary of the shape
    the mask was drawn from. The tip-to-tip length also carries the fitted
    line's own departure from the axis, which at a flat end can include up
    to ``(sqrt(2) - 1)`` half-widths per end where the centre line turns into
    a corner of the end face. Where thinning leaves a centre line covering
    only part of the cilium, as it can for a mask two pixels thick along a
    diagonal, both lengths are short.
    """
    array = as_path_array(path)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    fit, spans, total_len_px = _fit_and_arclength_px(array)
    scalars = length_scalars(*_arclength_and_chord_um(fit, spans, total_len_px, pixel_size))
    first, last = _end_extensions(fit, spans, centerline_mask)
    tip_to_tip_px = float(total_len_px) + first.extension_px + last.extension_px
    scalars["tip_to_tip_length_um"] = length_px_to_um(tip_to_tip_px, pixel_size)
    return scalars
