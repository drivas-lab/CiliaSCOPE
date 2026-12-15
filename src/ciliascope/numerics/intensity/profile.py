"""Intensity profiles along a centerline path.

The profile is the mean image intensity over a disk aperture centred on
points placed one pixel of arc length apart along the path (plus its far
endpoint). Coordinates are ``(row, col)`` in pixels; the aperture radius is
given in micrometres and converted once with
:func:`ciliascope.numerics.units.um_to_px`.

Notes
-----
The disk integral is taken from bilinearly interpolated samples on
concentric rings: radial index ``i`` of ``n_r`` sits at radius
``R * sqrt((i + 0.5) / n_r)``, the midpoints of ``n_r`` equal bins of the
disk-area coordinate ``u = r^2 / R^2``, so every ring represents the same
area; angular index ``j`` of ``n_t`` sits at ``theta = 2*pi*j / n_t``.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import cumulative_chord_length_unchecked
from ciliascope.numerics.units import um_to_px, validate_pixel_size_um

# The fixed densities are characterized in the tests against independent
# Cartesian integration of the bilinear image. A 1% relative-error target is
# not met for every tent-field aperture, so these counts do not imply a
# uniform accuracy bound for arbitrary images.
#: Minimum midpoint samples in the disk-area coordinate u = r^2 / R^2.
MIN_DISK_RADIAL_SAMPLES = 16
#: Minimum angular samples on each circular sampling ring.
MIN_DISK_ANGULAR_SAMPLES = 64
#: Radial sample density per pixel of aperture radius above the 1 px floor.
DISK_RADIAL_SAMPLES_PER_PIXEL_RADIUS = 16.0
#: Angular sample density per pixel of aperture radius above the 1 px floor.
DISK_ANGULAR_SAMPLES_PER_PIXEL_RADIUS = 64.0

# Upper bound on the (points x samples) block evaluated at once, so a long
# path with a wide aperture does not allocate one very large temporary.
_SAMPLE_BLOCK = 2_000_000


def float_image(image) -> np.ndarray:
    """``image`` as a 2-D float64 array; float32 is widened exactly.

    Parameters
    ----------
    image
        2-D float32 or float64 ``numpy.ndarray``.

    Returns
    -------
    numpy.ndarray
        The image as float64.

    Raises
    ------
    ValueError
        For anything other than a 2-D float32 or float64 ``numpy.ndarray``:
        integer detector images must be converted by the caller, which knows
        whether a scale applies.
    """
    if (
        isinstance(image, np.ndarray)
        and image.ndim == 2
        and image.dtype in (np.float64, np.float32)
    ):
        return np.asarray(image, dtype=np.float64)
    raise ValueError("image must be a float32 or float64 numpy.ndarray with shape (H, W)")


def _float64_path(path) -> np.ndarray:
    if not (isinstance(path, np.ndarray) and path.ndim == 2 and path.dtype == np.float64):
        raise TypeError("path must be a float64 numpy.ndarray with shape (N, 2)")
    return path


def _validate_profile_path(path: np.ndarray) -> None:
    if path.shape[0] == 0:
        raise ValueError("path must contain at least one point")
    if path.shape[1] != 2:
        raise ValueError(f"path must have shape (N, 2), got {path.shape[1]} columns")
    bad = np.argwhere(~np.isfinite(path))
    if bad.size:
        index, axis = (int(v) for v in bad[0])
        raise ValueError(
            f"path contains non-finite coordinate at point {index}, axis {axis}: "
            f"{float_text(float(path[index, axis]))}"
        )


def _validate_image(image: np.ndarray) -> None:
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image must have non-zero row and column extent")
    bad = np.argwhere(~np.isfinite(image))
    if bad.size:
        row, col = (int(v) for v in bad[0])
        raise ValueError(
            f"image contains non-finite intensity at row {row}, col {col}: "
            f"{float_text(float(image[row, col]))}"
        )


# Overflow to infinity is checked explicitly where the definition rejects it;
# numpy's floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def intensity_profile_sample_path(path) -> np.ndarray:
    """Points one pixel of arc length apart along ``path``, plus its far endpoint.

    The targets are the arc lengths ``0, 1, 2, ...`` strictly below the total
    chord length, followed by the total itself; each target is placed on the
    piecewise-linear interpolant of ``path``. A zero-length segment is
    entered at its start (interpolation parameter ``0``).

    Parameters
    ----------
    path
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates.

    Returns
    -------
    numpy.ndarray
        ``(M, 2)`` float64 array. A single-point path is returned as a copy,
        and a path whose points all coincide gives its first point.

    Raises
    ------
    TypeError
        If ``path`` is not a 2-D float64 array.
    ValueError
        On an empty path, a column count other than two, a non-finite
        coordinate, or a chord length that overflows to infinity.
    """
    path = _float64_path(path)
    _validate_profile_path(path)
    n = path.shape[0]
    if n == 1:
        return path.copy()

    cumulative_s = cumulative_chord_length_unchecked(path).tolist()
    total_length = cumulative_s[n - 1]
    if not math.isfinite(total_length):
        # Finite coordinates near the float limit can still overflow the
        # chord sum; one-pixel targets up to infinity would never end.
        raise ValueError("path chord length is not finite")
    if total_length == 0.0:
        return path[0:1, :].copy()

    targets: list[float] = []
    current = 0.0
    while current < total_length:
        targets.append(current)
        current += 1.0
    if targets[-1] != total_length:
        targets.append(total_length)

    rows = path[:, 0].tolist()
    cols = path[:, 1].tolist()
    out = np.zeros((len(targets), 2), dtype=np.float64)
    segment = 0
    for index, target_s in enumerate(targets):
        while segment + 1 < n - 1 and cumulative_s[segment + 1] < target_s:
            segment += 1
        seg_start = cumulative_s[segment]
        seg_len = cumulative_s[segment + 1] - seg_start
        t = 0.0 if seg_len == 0.0 else (target_s - seg_start) / seg_len
        out[index, 0] = rows[segment] + t * (rows[segment + 1] - rows[segment])
        out[index, 1] = cols[segment] + t * (cols[segment + 1] - cols[segment])
    return out


def disk_radial_samples(radius_px: float) -> int:
    """Number of radial midpoint samples for an aperture of ``radius_px`` pixels.

    Parameters
    ----------
    radius_px : float
        Aperture radius in pixels.

    Returns
    -------
    int
        ``max(MIN_DISK_RADIAL_SAMPLES,
        ceil(DISK_RADIAL_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1)))``.

    Raises
    ------
    ValueError
        If ``radius_px`` is not positive and finite, or the sample count is
        not finite.
    """
    if not math.isfinite(radius_px) or radius_px <= 0.0:
        raise ValueError("radius_px must be a positive finite number")
    if not math.isfinite(DISK_RADIAL_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1.0)):
        raise ValueError("radius_px produces a non-finite radial sample count")
    return max(
        MIN_DISK_RADIAL_SAMPLES,
        int(math.ceil(DISK_RADIAL_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1.0))),
    )


def disk_angular_samples(radius_px: float) -> int:
    """Number of angular samples per ring for an aperture of ``radius_px`` pixels.

    Parameters
    ----------
    radius_px : float
        Aperture radius in pixels.

    Returns
    -------
    int
        ``max(MIN_DISK_ANGULAR_SAMPLES,
        ceil(DISK_ANGULAR_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1)))``.

    Raises
    ------
    ValueError
        If ``radius_px`` is not positive and finite, or the sample count is
        not finite.
    """
    if not math.isfinite(radius_px) or radius_px <= 0.0:
        raise ValueError("radius_px must be a positive finite number")
    if not math.isfinite(DISK_ANGULAR_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1.0)):
        raise ValueError("radius_px produces a non-finite angular sample count")
    return max(
        MIN_DISK_ANGULAR_SAMPLES,
        int(math.ceil(DISK_ANGULAR_SAMPLES_PER_PIXEL_RADIUS * max(radius_px, 1.0))),
    )


def _bilinear(image: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Bilinear interpolation at non-negative in-image ``(row, col)`` positions.

    The lower corner is the floor of each coordinate; the upper corner is
    clamped to the last row/column, which only matters for a coordinate that
    lands exactly on the last index (its weight is then zero).
    """
    nrows, ncols = image.shape
    row0 = np.floor(row).astype(np.intp)
    col0 = np.floor(col).astype(np.intp)
    row1 = np.minimum(row0 + 1, nrows - 1)
    col1 = np.minimum(col0 + 1, ncols - 1)
    row_t = row - row0
    col_t = col - col0
    top = image[row0, col0] * (1.0 - col_t) + image[row0, col1] * col_t
    bottom = image[row1, col0] * (1.0 - col_t) + image[row1, col1] * col_t
    return top * (1.0 - row_t) + bottom * row_t


def _disk_average_at_points(sample_path: np.ndarray, image: np.ndarray, radius_px: float) -> np.ndarray:
    n_r = disk_radial_samples(radius_px)
    n_t = disk_angular_samples(radius_px)
    nrows, ncols = image.shape
    rows = sample_path[:, 0]
    cols = sample_path[:, 1]
    for index in range(sample_path.shape[0]):
        row = float(rows[index])
        col = float(cols[index])
        if (
            row - radius_px < 0.0
            or col - radius_px < 0.0
            or row + radius_px > float(nrows - 1)
            or col + radius_px > float(ncols - 1)
        ):
            raise ValueError(
                f"sampling window for path point {index} at "
                f"({float_text(row)}, {float_text(col)}) with radius "
                f"{float_text(radius_px)} px crosses the image boundary"
            )

    # Ring offsets in loop order, radial-major then angular. math.sin/cos are
    # the platform libm, evaluated per angle exactly as a scalar loop would.
    scales = np.array([radius_px * math.sqrt((i + 0.5) / n_r) for i in range(n_r)])
    sin_t = np.array([math.sin(math.tau * j / n_t) for j in range(n_t)])
    cos_t = np.array([math.cos(math.tau * j / n_t) for j in range(n_t)])
    d_row = (scales[:, None] * sin_t[None, :]).ravel()
    d_col = (scales[:, None] * cos_t[None, :]).ravel()
    count = float(n_r * n_t)

    profile = np.empty(sample_path.shape[0], dtype=np.float64)
    block = max(1, _SAMPLE_BLOCK // d_row.size)
    for start in range(0, sample_path.shape[0], block):
        stop = min(start + block, sample_path.shape[0])
        samples = _bilinear(
            image,
            rows[start:stop, None] + d_row[None, :],
            cols[start:stop, None] + d_col[None, :],
        )
        # Sequential sum in sample order, starting from positive zero.
        # Adding zero at the end preserves every nonzero result and restores
        # the accumulator's positive sign when all samples are negative zero.
        profile[start:stop] = (np.cumsum(samples, axis=1)[:, -1] + 0.0) / count
    if not np.all(np.isfinite(profile)):
        raise ValueError("disk intensity average produced a non-finite value")
    return profile


# Overflow to infinity is checked explicitly where the definition rejects it;
# numpy's floating-point warnings would only repeat that check.
@np.errstate(over="ignore", invalid="ignore")
def intensity_profile_disk_sampled_path(path, image, pixel_size_um: float, radius_um: float) -> np.ndarray:
    """Mean image intensity over a disk aperture at each point of an already-sampled path.

    Parameters
    ----------
    path
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates,
        normally the output of :func:`intensity_profile_sample_path`.
    image
        2-D float32 or float64 array in detector units.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    radius_um : float
        Aperture radius in micrometres, converted to pixels at
        ``pixel_size_um``.

    Returns
    -------
    numpy.ndarray
        Length-``N`` float64 array in detector units.

    Raises
    ------
    TypeError
        If ``path`` is not a 2-D float64 array.
    ValueError
        On an image that is not 2-D float32 or float64, an invalid pixel
        size, an empty or non-finite path, an empty or non-finite image, a
        non-positive radius, an aperture that crosses the image boundary at
        any point, or a non-finite arithmetic result.

    Notes
    -----
    The aperture uses ``max(16, ceil(16 * max(R, 1)))`` radial and
    ``max(64, ceil(64 * max(R, 1)))`` angular samples for a radius of ``R``
    pixels (ring placement: the module Notes). Every sample is bilinearly
    interpolated, and the samples are averaged with equal weight (each ring
    carries equal area): summed left to right in radial-major, then angular,
    order from positive zero and divided by the sample count.
    """
    path = _float64_path(path)
    image = float_image(image)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    _validate_profile_path(path)
    _validate_image(image)
    radius_um = float(radius_um)
    if not (math.isfinite(radius_um) and radius_um > 0.0):
        raise ValueError(
            f"radius_um must be a positive finite number, got {float_text(radius_um)}"
        )
    radius_px = um_to_px(radius_um, pixel_size_um)
    return _disk_average_at_points(path, image, radius_px)

