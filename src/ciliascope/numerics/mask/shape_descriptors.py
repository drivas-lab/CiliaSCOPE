"""Binary-mask shape descriptors: area, perimeter, second-moment ellipse, solidity.

Perimeter and solidity are scikit-image's regionprops definitions; the
ellipse axes and eccentricity are those of regionprops' second-moment
ellipse, evaluated in double-double arithmetic.

Notes
-----
The perimeter is that of ``skimage.measure.perimeter(image, neighborhood=4)``:
the same per-pixel weights, summed in row-major order, which can differ from
scikit-image's weighted histogram sum in the last bit. Solidity is
``area / area_convex``, the convex area being the pixel count of
``skimage.morphology.convex_hull_image``.

The ellipse axes and eccentricity are those of the ellipse with the same
normalised second central moments as the mask (regionprops
``axis_major_length``, ``axis_minor_length``, ``eccentricity``): the
inertia-tensor eigenvalues ``lambda`` give axis lengths ``4 sqrt(lambda)``.
The centroid, central moments and eigenvalues are accumulated in
double-double arithmetic (:mod:`ciliascope.numerics.double_double`), because
the float64 centred sums of a large object lose bits to cancellation. Two
degenerate cases are decided exactly on integer moments rather than by
comparing rounded eigenvalues: an isotropic moment tensor (equal centred
second moments and zero cross moment) has equal eigenvalues, and a mask whose
pixel centres are collinear has a zero minor eigenvalue.

The perimeter code sum and the double-double moment sums are compiled
(numba); they run once per object in a nucleus feature table, where a plain
numpy version is several times slower over a field. scikit-image's
``regionprops`` axes, from float64 central moments and a float64
eigensolver, are not used: on small test masks they miss the correctly
rounded value of an 80-digit evaluation that the double-double result
matches, and on real cilium masks they depart from the double-double values
by up to 8e-14 relative.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit
from ciliascope.numerics.double_double import (
    dd_add,
    dd_div,
    dd_eq,
    dd_eq_f64,
    dd_lt_f64,
    dd_mul,
    dd_sqrt,
    dd_sub,
)
from ciliascope.numerics.mask._validation import bool_mask
from ciliascope.numerics.mask.connected_components import _nonnegative_integer
from ciliascope.numerics.units import px2_to_um2, px_to_um, validate_pixel_size_um

__all__ = [
    "MAX_EXACT_F64_INTEGER",
    "ShapeDescriptorError",
    "ShapeMoments",
    "component_centroid",
    "compute_shape_area_um2",
    "compute_shape_axis_major_length_um",
    "compute_shape_axis_minor_length_um",
    "compute_shape_axis_ratio",
    "compute_shape_eccentricity",
    "compute_shape_form_factor",
    "compute_shape_moments_um",
    "compute_shape_perimeter_um",
    "compute_shape_solidity",
    "convex_hull_image",
    "foreground_bounds",
    "principal_axis_unit_vector",
]

#: Largest integer count a float64 represents exactly (2**53). Pixel counts
#: above it would lose integer precision once converted for area arithmetic.
MAX_EXACT_F64_INTEGER = 1 << 53


class ShapeDescriptorError(ValueError):
    """A shape descriptor is undefined for this mask.

    Raised by :func:`compute_shape_moments_um` and
    :func:`compute_shape_solidity`, whose callers (the nucleus feature table)
    restate the failure for the object being measured. The other
    ``compute_shape_*`` scalar functions raise a plain ``ValueError`` with the
    same message.

    Attributes
    ----------
    kind : str
        The rule that failed: ``"empty_mask"`` (zero extent),
        ``"no_foreground"``, ``"area_not_exactly_representable"``,
        ``"zero_convex_area_for_solidity"`` or ``"non_finite_geometry"``.
    pixels : int or None
        The offending pixel count for ``"area_not_exactly_representable"``,
        otherwise ``None``.
    """

    def __init__(self, kind: str, message: str, *, pixels: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.pixels = pixels


def _empty_mask() -> ShapeDescriptorError:
    return ShapeDescriptorError("empty_mask", "shape mask has zero extent")


def _no_foreground() -> ShapeDescriptorError:
    return ShapeDescriptorError("no_foreground", "shape mask contains no foreground pixels")


def _area_not_exact(pixels: int) -> ShapeDescriptorError:
    return ShapeDescriptorError(
        "area_not_exactly_representable",
        f"shape area pixel count {pixels} is not exactly representable as float64",
        pixels=pixels,
    )


def _non_finite(operation: str) -> ShapeDescriptorError:
    return ShapeDescriptorError("non_finite_geometry", f"{operation} produced a non-finite value")


class ShapeMoments(NamedTuple):
    """Area, perimeter and second-moment ellipse of one mask.

    Attributes
    ----------
    area_um2 : float
        Foreground area in square micrometres.
    perimeter_um : float
        4-neighbourhood perimeter in micrometres.
    eccentricity : float
        ``sqrt(1 - lambda_minor / lambda_major)``, dimensionless.
    axis_major_length_um : float
        ``4 sqrt(lambda_major)`` in micrometres.
    axis_minor_length_um : float
        ``4 sqrt(lambda_minor)`` in micrometres.
    """

    area_um2: float
    perimeter_um: float
    eccentricity: float
    axis_major_length_um: float
    axis_minor_length_um: float


def _validated_foreground_count(mask: np.ndarray) -> int:
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise _empty_mask()
    count = int(np.count_nonzero(mask))
    if count == 0:
        raise _no_foreground()
    if count > MAX_EXACT_F64_INTEGER:
        raise _area_not_exact(count)
    return count


def foreground_bounds(mask) -> tuple[int, int, int, int] | None:
    """Half-open bounding box of the ``True`` pixels of a 2-D boolean mask.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    tuple of int or None
        ``(row_start, row_end_exclusive, col_start, col_end_exclusive)``, or
        ``None`` when the mask has no foreground.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D.
    """
    array = bool_mask(mask)
    rows = np.flatnonzero(array.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(array.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _crop_to_foreground_bounds(mask: np.ndarray) -> np.ndarray:
    bounds = foreground_bounds(mask)
    if bounds is None:
        raise _no_foreground()
    row_start, row_end, col_start, col_end = bounds
    return mask[row_start:row_end, col_start:col_end]


# ----------------------------------------------------------------------------
# Perimeter (scikit-image measure.perimeter, neighborhood=4)
# ----------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)

#: scikit-image's perimeter weight per neighbourhood code. A border pixel's
#: code is 1 for itself, plus 2 per 4-connected border neighbour, plus 10 per
#: diagonal border neighbour; straight runs weigh 1, diagonal steps sqrt(2),
#: and corners (1 + sqrt(2)) / 2 (skimage.measure._regionprops_utils).
_PERIMETER_WEIGHTS = np.zeros(51, dtype=np.float64)
for _code in (5, 7, 15, 17, 25, 27):
    _PERIMETER_WEIGHTS[_code] = 1.0
for _code in (21, 33):
    _PERIMETER_WEIGHTS[_code] = _SQRT2
for _code in (13, 23):
    _PERIMETER_WEIGHTS[_code] = (1.0 + _SQRT2) / 2.0
del _code


@cached_njit
def _foreground(mask, row, col):
    rows, cols = mask.shape
    return row >= 0 and col >= 0 and row < rows and col < cols and mask[row, col]


@cached_njit
def _perimeter_neighborhood4_px(mask, weights):
    """Sum of perimeter weights over every pixel, row-major and left to right."""
    rows, cols = mask.shape
    border = np.zeros((rows, cols), dtype=np.bool_)
    for row in range(rows):
        for col in range(cols):
            if not mask[row, col]:
                continue
            eroded = (
                _foreground(mask, row - 1, col)
                and _foreground(mask, row + 1, col)
                and _foreground(mask, row, col - 1)
                and _foreground(mask, row, col + 1)
            )
            border[row, col] = not eroded
    perimeter = 0.0
    for row in range(rows):
        for col in range(cols):
            code = 0
            if border[row, col]:
                code += 1
            code += 2 * (
                int(_foreground(border, row - 1, col))
                + int(_foreground(border, row + 1, col))
                + int(_foreground(border, row, col - 1))
                + int(_foreground(border, row, col + 1))
            )
            code += 10 * (
                int(_foreground(border, row - 1, col - 1))
                + int(_foreground(border, row - 1, col + 1))
                + int(_foreground(border, row + 1, col - 1))
                + int(_foreground(border, row + 1, col + 1))
            )
            perimeter += weights[code]
    return perimeter


# ----------------------------------------------------------------------------
# Second-moment ellipse
# ----------------------------------------------------------------------------


@cached_njit
def _max_zero(hi, lo):
    if dd_lt_f64(hi, lo, 0.0):
        return 0.0, 0.0
    return hi, lo


@cached_njit
def _second_moment_axes(rows, cols, count, isotropic, collinear):
    """Ellipse axes ``4 sqrt(lambda)`` and eccentricity from double-double moments.

    ``rows`` and ``cols`` are the foreground pixel coordinates in row-major
    order. Returns ``(axis_major_px, axis_minor_px, eccentricity,
    centroid_finite)``.
    """
    n_hi = float(count)
    row_hi = 0.0
    row_lo = 0.0
    col_hi = 0.0
    col_lo = 0.0
    for index in range(rows.size):
        row_hi, row_lo = dd_add(row_hi, row_lo, float(rows[index]), 0.0)
        col_hi, col_lo = dd_add(col_hi, col_lo, float(cols[index]), 0.0)
    centroid_row_hi, centroid_row_lo = dd_div(row_hi, row_lo, n_hi, 0.0)
    centroid_col_hi, centroid_col_lo = dd_div(col_hi, col_lo, n_hi, 0.0)
    if not (math.isfinite(centroid_row_hi) and math.isfinite(centroid_col_hi)):
        return math.nan, math.nan, math.nan, False

    mu20_hi = 0.0
    mu20_lo = 0.0
    mu02_hi = 0.0
    mu02_lo = 0.0
    mu11_hi = 0.0
    mu11_lo = 0.0
    for index in range(rows.size):
        dr_hi, dr_lo = dd_sub(float(rows[index]), 0.0, centroid_row_hi, centroid_row_lo)
        dc_hi, dc_lo = dd_sub(float(cols[index]), 0.0, centroid_col_hi, centroid_col_lo)
        p_hi, p_lo = dd_mul(dr_hi, dr_lo, dr_hi, dr_lo)
        mu20_hi, mu20_lo = dd_add(mu20_hi, mu20_lo, p_hi, p_lo)
        p_hi, p_lo = dd_mul(dc_hi, dc_lo, dc_hi, dc_lo)
        mu02_hi, mu02_lo = dd_add(mu02_hi, mu02_lo, p_hi, p_lo)
        p_hi, p_lo = dd_mul(dr_hi, dr_lo, dc_hi, dc_lo)
        mu11_hi, mu11_lo = dd_add(mu11_hi, mu11_lo, p_hi, p_lo)

    t00_hi, t00_lo = dd_div(mu02_hi, mu02_lo, n_hi, 0.0)
    t11_hi, t11_lo = dd_div(mu20_hi, mu20_lo, n_hi, 0.0)
    t01_hi, t01_lo = dd_div(-mu11_hi, -mu11_lo, n_hi, 0.0)
    s_hi, s_lo = dd_add(t00_hi, t00_lo, t11_hi, t11_lo)
    half_hi, half_lo = dd_div(s_hi, s_lo, 2.0, 0.0)
    d_hi, d_lo = dd_sub(t00_hi, t00_lo, t11_hi, t11_lo)
    delta_hi, delta_lo = dd_div(d_hi, d_lo, 2.0, 0.0)
    if isotropic:
        root_hi = 0.0
        root_lo = 0.0
    else:
        a_hi, a_lo = dd_mul(delta_hi, delta_lo, delta_hi, delta_lo)
        b_hi, b_lo = dd_mul(t01_hi, t01_lo, t01_hi, t01_lo)
        r_hi, r_lo = dd_add(a_hi, a_lo, b_hi, b_lo)
        root_hi, root_lo = dd_sqrt(r_hi, r_lo)

    m_hi, m_lo = dd_add(half_hi, half_lo, root_hi, root_lo)
    major_hi, major_lo = _max_zero(m_hi, m_lo)
    if collinear:
        minor_hi = 0.0
        minor_lo = 0.0
    else:
        m_hi, m_lo = dd_sub(half_hi, half_lo, root_hi, root_lo)
        minor_hi, minor_lo = _max_zero(m_hi, m_lo)

    q_hi, q_lo = dd_sqrt(major_hi, major_lo)
    axis_major = dd_mul(4.0, 0.0, q_hi, q_lo)[0]
    q_hi, q_lo = dd_sqrt(minor_hi, minor_lo)
    axis_minor = dd_mul(4.0, 0.0, q_hi, q_lo)[0]
    if dd_eq_f64(major_hi, major_lo, 0.0):
        eccentricity = 0.0
    elif dd_eq(major_hi, major_lo, minor_hi, minor_lo):
        eccentricity = 0.0
    else:
        ratio_hi, ratio_lo = dd_div(minor_hi, minor_lo, major_hi, major_lo)
        v_hi, v_lo = dd_sub(1.0, 0.0, ratio_hi, ratio_lo)
        v_hi, v_lo = _max_zero(v_hi, v_lo)
        eccentricity = dd_sqrt(v_hi, v_lo)[0]
    return axis_major, axis_minor, eccentricity, True


def _integer_row_moments(mask: np.ndarray) -> tuple[list[int], list[int], list[int]]:
    """Exact counts, column sums and squared-column sums for each mask row.

    A full row maximises each nonnegative reduction. The sum of squares
    ``n*(n-1)*(2*n-1)//6`` bounds both the int64 products and their sum.
    Rows beyond that bound use unbounded Python integers throughout.
    """
    width = mask.shape[1]
    counts = mask.sum(axis=1, dtype=np.int64).tolist()
    max_squares = width * (width - 1) * (2 * width - 1) // 6
    if max_squares <= np.iinfo(np.int64).max:
        columns = np.arange(width, dtype=np.int64)
        as_int = mask.astype(np.int64)
        return counts, (as_int @ columns).tolist(), (as_int @ (columns * columns)).tolist()
    sums = []
    squares = []
    for row in mask:
        columns = np.flatnonzero(row).tolist()
        sums.append(sum(columns))
        squares.append(sum(column * column for column in columns))
    return counts, sums, squares


def _integer_moment_is_isotropic(mask: np.ndarray) -> bool:
    """Exact test that the centred second-moment tensor is a multiple of the identity.

    ``n*sum(r^2) - sum(r)^2 == n*sum(c^2) - sum(c)^2`` and
    ``n*sum(r*c) - sum(r)*sum(c) == 0`` on integer pixel coordinates. The
    per-row sums use int64 only when their exact upper bound fits; all
    remaining products are formed in Python integers, which do not overflow.
    """
    row_counts, row_col_sums, row_col2_sums = _integer_row_moments(mask)
    count = row_sum = row2_sum = col_sum = col2_sum = row_col_sum = 0
    for row, (n_row, c_row, c2_row) in enumerate(zip(row_counts, row_col_sums, row_col2_sums)):
        count += n_row
        row_sum += row * n_row
        row2_sum += row * row * n_row
        col_sum += c_row
        col2_sum += c2_row
        row_col_sum += row * c_row
    row_centered = count * row2_sum - row_sum * row_sum
    col_centered = count * col2_sum - col_sum * col_sum
    cross_centered = count * row_col_sum - row_sum * col_sum
    return row_centered == col_centered and cross_centered == 0


def _points_are_collinear(rows: np.ndarray, cols: np.ndarray) -> bool:
    """Exact test that every foreground pixel centre lies on one line.

    The line runs through the first foreground pixel (row-major) and the next
    pixel distinct from it; every pixel must have a zero integer cross product
    with that axis.
    """
    if rows.size < 3:
        return True
    origin_row = int(rows[0])
    origin_col = int(cols[0])
    coordinates = zip(rows.tolist(), cols.tolist())
    for row, col in coordinates:
        axis_row = row - origin_row
        axis_col = col - origin_col
        if axis_row != 0 or axis_col != 0:
            break
    else:
        return True
    return all(
        axis_row * (col - origin_col) == axis_col * (row - origin_row)
        for row, col in coordinates
    )


def _moment_axes_and_eccentricity(mask: np.ndarray, count: int) -> tuple[float, float, float]:
    rows, cols = np.nonzero(mask)
    isotropic = _integer_moment_is_isotropic(mask)
    collinear = _points_are_collinear(rows, cols)
    axis_major, axis_minor, eccentricity, centroid_finite = _second_moment_axes(
        rows.astype(np.int64), cols.astype(np.int64), count, isotropic, collinear
    )
    if not centroid_finite:
        raise _non_finite("shape centroid")
    if not (
        math.isfinite(axis_major) and math.isfinite(axis_minor) and math.isfinite(eccentricity)
    ):
        raise _non_finite("shape second-moment ellipse descriptors")
    return float(axis_major), float(axis_minor), float(eccentricity)


def _plain_errors(function, *args):
    """Call ``function``; a :class:`ShapeDescriptorError` leaves as a plain ``ValueError``."""
    try:
        return function(*args)
    except ShapeDescriptorError as error:
        raise ValueError(str(error)) from None


def _shape_moments(mask: np.ndarray, pixel_size_um: float) -> ShapeMoments:
    count = _validated_foreground_count(mask)
    area_um2 = px2_to_um2(float(count), pixel_size_um)
    if not (math.isfinite(area_um2) and area_um2 >= 0.0):
        raise _non_finite("shape area unit conversion")
    bounded = np.ascontiguousarray(_crop_to_foreground_bounds(mask))
    perimeter_um = px_to_um(_perimeter_neighborhood4_px(bounded, _PERIMETER_WEIGHTS), pixel_size_um)
    if not math.isfinite(perimeter_um):
        raise _non_finite("shape perimeter unit conversion")
    major_px, minor_px, eccentricity = _moment_axes_and_eccentricity(bounded, count)
    axis_major_um = px_to_um(major_px, pixel_size_um)
    if not math.isfinite(axis_major_um):
        raise _non_finite("shape major-axis unit conversion")
    axis_minor_um = px_to_um(minor_px, pixel_size_um)
    if not math.isfinite(axis_minor_um):
        raise _non_finite("shape minor-axis unit conversion")
    return ShapeMoments(
        area_um2=float(area_um2),
        perimeter_um=float(perimeter_um),
        eccentricity=eccentricity,
        axis_major_length_um=float(axis_major_um),
        axis_minor_length_um=float(axis_minor_um),
    )


def compute_shape_moments_um(mask, pixel_size_um: float) -> ShapeMoments:
    """Area, 4-neighbourhood perimeter and second-moment ellipse of a 2-D boolean mask.

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    ShapeMoments
        Lengths in micrometres, the area in square micrometres.

    Raises
    ------
    ShapeDescriptorError
        A ``ValueError``, for a zero-extent mask, a mask without foreground, a
        foreground count above :data:`MAX_EXACT_F64_INTEGER`, or a non-finite
        result.
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D or ``pixel_size_um`` is not finite and
        strictly positive.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _shape_moments(bool_mask(mask), pixel_size_um)


def compute_shape_area_um2(mask, pixel_size_um: float) -> float:
    """Foreground area of a 2-D boolean mask in square micrometres (regionprops ``area``).

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Area in square micrometres.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        For every failure :func:`compute_shape_moments_um` reports, raised as
        a plain ``ValueError``.
    """
    array = bool_mask(mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _plain_errors(_shape_moments, array, pixel_size_um).area_um2


def compute_shape_perimeter_um(mask, pixel_size_um: float) -> float:
    """Perimeter in micrometres, scikit-image ``measure.perimeter(neighborhood=4)``.

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Perimeter in micrometres.

    Raises
    ------
    TypeError, ValueError
        As :func:`compute_shape_area_um2`.
    """
    array = bool_mask(mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _plain_errors(_shape_moments, array, pixel_size_um).perimeter_um


def compute_shape_form_factor(mask, pixel_size_um: float) -> float:
    """Form factor ``4 pi area / perimeter^2``: 1 for a disc, smaller for elongated shapes.

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        The dimensionless form factor.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        As :func:`compute_shape_area_um2`; also when the perimeter is zero (a
        single pixel has no 4-neighbourhood border code with a positive
        weight), the squared perimeter underflows to zero, or the result is
        not finite.
    """
    array = bool_mask(mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    moments = _plain_errors(_shape_moments, array, pixel_size_um)
    if moments.perimeter_um == 0.0:
        raise ValueError("perimeter is zero, so form factor is undefined")
    perimeter_squared_um2 = moments.perimeter_um * moments.perimeter_um
    if perimeter_squared_um2 == 0.0:
        raise ValueError("pixel_size_um makes the squared perimeter underflow to zero")
    form_factor = 4.0 * math.pi * moments.area_um2 / perimeter_squared_um2
    if not math.isfinite(form_factor):
        raise ValueError(str(_non_finite("shape form factor")))
    return form_factor


def compute_shape_eccentricity(mask) -> float:
    """Eccentricity of the second-moment ellipse, ``sqrt(1 - lambda_minor / lambda_major)``.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    float
        Dimensionless; 0 for an isotropic shape or a single pixel.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D, has zero extent or no foreground, has a
        foreground count above :data:`MAX_EXACT_F64_INTEGER`, or gives a
        non-finite result.
    """
    return _plain_errors(_eccentricity, bool_mask(mask))


def _eccentricity(mask: np.ndarray) -> float:
    count = _validated_foreground_count(mask)
    bounded = np.ascontiguousarray(_crop_to_foreground_bounds(mask))
    return _moment_axes_and_eccentricity(bounded, count)[2]


def compute_shape_axis_major_length_um(mask, pixel_size_um: float) -> float:
    """Major axis ``4 sqrt(lambda_major)`` of the second-moment ellipse, in micrometres.

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Major axis length in micrometres.

    Raises
    ------
    TypeError, ValueError
        As :func:`compute_shape_area_um2`.
    """
    array = bool_mask(mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _plain_errors(_shape_moments, array, pixel_size_um).axis_major_length_um


def compute_shape_axis_minor_length_um(mask, pixel_size_um: float) -> float:
    """Minor axis ``4 sqrt(lambda_minor)`` of the second-moment ellipse, in micrometres.

    Parameters
    ----------
    mask
        2-D boolean mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        Minor axis length in micrometres; 0 when the pixel centres are
        collinear.

    Raises
    ------
    TypeError, ValueError
        As :func:`compute_shape_area_um2`.
    """
    array = bool_mask(mask)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return _plain_errors(_shape_moments, array, pixel_size_um).axis_minor_length_um


def compute_shape_axis_ratio(mask) -> float:
    """Major over minor axis of the second-moment ellipse, ``sqrt(lambda_major / lambda_minor)``.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    float
        Dimensionless ratio, independent of the mask's orientation. A single
        pixel reads 1, and a mask whose pixel centres are collinear, which
        has no minor axis, reads ``math.inf``.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        As :func:`compute_shape_eccentricity`.

    Notes
    -----
    The ratio of the ``axis_major_length_um`` and ``axis_minor_length_um``
    this module reports for the same mask, read at a unit pixel size so no
    unit conversion enters it. It is 1 for an isotropic moment tensor, which
    every continuum shape with three-fold or higher rotational symmetry has
    (a disc, a square, a regular polygon); a rasterized one departs from 1
    only by its pixelation.
    """
    moments = _plain_errors(_shape_moments, bool_mask(mask), 1.0)
    if moments.axis_major_length_um == 0.0:
        return 1.0
    if moments.axis_minor_length_um == 0.0:
        return math.inf
    return moments.axis_major_length_um / moments.axis_minor_length_um


# ----------------------------------------------------------------------------
# Convex hull and solidity
# ----------------------------------------------------------------------------


def convex_hull_image(mask) -> np.ndarray:
    """Filled convex hull of a 2-D boolean mask, ``skimage.morphology.convex_hull_image``.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    numpy.ndarray
        Boolean mask, ``True`` where the pixel centre lies inside or on the
        hull of the four edge midpoints of every foreground pixel. An empty
        mask returns all background.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D.

    Notes
    -----
    Each pixel contributes a diamond rather than its square's corners.
    Collinear pixel centres still span a hull of their diamonds, so
    rasterisation can fill gaps between those pixels.
    """
    array = bool_mask(mask)
    if not array.any():
        return np.zeros(array.shape, dtype=bool)
    # scikit-image is loaded here, not with the module: label geometry that
    # never asks for a hull imports this module and must load without it.
    from skimage.morphology import convex_hull_image as skimage_convex_hull_image

    return skimage_convex_hull_image(array)


def compute_shape_solidity(mask) -> float:
    """Solidity, foreground area over convex-hull area (regionprops ``solidity``).

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    float
        Dimensionless solidity in ``(0, 1]``; a mask that fills its own
        bounding box has solidity exactly 1.

    Raises
    ------
    ShapeDescriptorError
        For a zero-extent or empty mask, a zero convex area, a pixel count
        above :data:`MAX_EXACT_F64_INTEGER`, or a non-finite result.
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D.
    """
    array = bool_mask(mask)
    count = _validated_foreground_count(array)
    bounded = _crop_to_foreground_bounds(array)
    convex_area = int(np.count_nonzero(convex_hull_image(bounded)))
    if convex_area == 0:
        raise ShapeDescriptorError(
            "zero_convex_area_for_solidity", "convex area is zero, so solidity is undefined"
        )
    if convex_area > MAX_EXACT_F64_INTEGER:
        raise _area_not_exact(convex_area)
    solidity = count / convex_area
    if not math.isfinite(solidity):
        raise _non_finite("shape solidity")
    return solidity


# ----------------------------------------------------------------------------
# Point-set helpers for thresholded components
# ----------------------------------------------------------------------------


def component_centroid(points) -> tuple[float, float] | None:
    """Mean ``(row, col)`` of a set of integer pixel coordinates, or ``None`` when empty.

    The centroid of a thresholded component, equivalent to
    ``scipy.ndimage.center_of_mass`` over a boolean component.

    Parameters
    ----------
    points
        Iterable of ``(row, col)`` non-negative integer pixel coordinates.

    Returns
    -------
    tuple of float or None
        ``(mean_row, mean_col)``, or ``None`` for an empty set.

    Raises
    ------
    TypeError
        If a coordinate is a bool or not an integer.
    ValueError
        If a coordinate is negative or a coordinate sum is not finite as
        float64.

    Notes
    -----
    The coordinates are summed in float64, left to right in the order
    given, then divided by the count.
    """
    pairs = [
        (_nonnegative_integer(row, "points row"), _nonnegative_integer(col, "points col"))
        for row, col in points
    ]
    if not pairs:
        return None
    count = float(len(pairs))
    row_sum = 0.0
    col_sum = 0.0
    for row, col in pairs:
        try:
            row_sum += float(row)
            col_sum += float(col)
        except OverflowError:
            raise ValueError("points coordinates must be finite as float64") from None
    if not (math.isfinite(row_sum) and math.isfinite(col_sum)):
        raise ValueError("points coordinate sums must remain finite")
    return row_sum / count, col_sum / count


def principal_axis_unit_vector(points) -> tuple[float, float]:
    """Unit eigenvector of the dominant eigenvalue of a point set's covariance.

    Parameters
    ----------
    points
        Iterable of ``(row, col)`` coordinates.

    Returns
    -------
    tuple of float
        The principal-axis direction as ``(row, col)``, with its first
        non-zero component positive. An empty set, a set of identical
        points, or an isotropic set whose eigenvector is undefined returns
        ``(1.0, 0.0)``.

    Raises
    ------
    ValueError
        If a coordinate is not finite, or the covariance, eigenvalue or axis
        norm overflows or underflows.

    Notes
    -----
    The result matches the first right-singular vector of the mean-centred
    coordinate matrix (``np.linalg.svd(centered).vh[0]``) up to sign. For the
    symmetric 2x2 covariance ``[[a, b], [b, c]]`` the dominant eigenvalue is
    ``(a + c)/2 + sqrt(((a - c)/2)^2 + b^2)``; when ``b`` is zero the axes are
    the coordinate axes and the larger diagonal wins (the row axis on a
    tie).
    """
    try:
        pairs = [(float(row), float(col)) for row, col in points]
    except OverflowError:
        raise ValueError("points coordinates must be finite as float64") from None
    if any(not (math.isfinite(row) and math.isfinite(col)) for row, col in pairs):
        raise ValueError("points must contain only finite coordinates")
    count = len(pairs)
    if count == 0:
        return 1.0, 0.0
    count_f = float(count)
    total_row = 0.0
    total_col = 0.0
    for row, col in pairs:
        total_row += row
        total_col += col
    mean_row = total_row / count_f
    mean_col = total_col / count_f

    row_row = 0.0
    row_col = 0.0
    col_col = 0.0
    for row, col in pairs:
        d_row = row - mean_row
        d_col = col - mean_col
        row_row += d_row * d_row
        row_col += d_row * d_col
        col_col += d_col * d_col
    if not all(math.isfinite(value) for value in (row_row, row_col, col_col)):
        raise ValueError("points covariance must remain finite")
    if row_row == 0.0 and row_col == 0.0 and col_col == 0.0:
        if any(pair != pairs[0] for pair in pairs[1:]):
            raise ValueError("points covariance underflowed for distinct coordinates")
        return 1.0, 0.0

    trace_half = (row_row + col_col) / 2.0
    half_difference = (row_row - col_col) / 2.0
    root = math.sqrt(half_difference * half_difference + row_col * row_col)
    dominant_eigenvalue = trace_half + root
    if not math.isfinite(dominant_eigenvalue):
        raise ValueError("points covariance eigenvalue must remain finite")
    if row_col != 0.0:
        axis_row, axis_col = dominant_eigenvalue - col_col, row_col
    elif row_row >= col_col:
        axis_row, axis_col = 1.0, 0.0
    else:
        axis_row, axis_col = 0.0, 1.0
    norm = math.sqrt(axis_row * axis_row + axis_col * axis_col)
    if not math.isfinite(norm):
        raise ValueError("points principal-axis norm must remain finite")
    if norm == 0.0:
        raise ValueError("points principal-axis norm underflowed to zero")
    axis_row /= norm
    axis_col /= norm
    if axis_row < 0.0 or (axis_row == 0.0 and axis_col < 0.0):
        axis_row = -axis_row
        axis_col = -axis_col
    return axis_row, axis_col
