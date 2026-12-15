"""Width profile of a cilium from the Euclidean distance transform of its mask,
sampled along the centerline, and the summary statistics over that profile.

Width aggregates over base, middle and tip windows are in
:mod:`ciliascope.numerics.width.aggregates`. The exposed unit-square faces of
a mask, used by the square-union distances, are
:func:`ciliascope.numerics.geometry.boundary_faces`.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry.path import as_path_array, cumulative_chord_length
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um


# ── Width summary ──────────────────────────────────────────────────


def compute_width_summary(width_profile_um, path) -> dict:
    """Arclength-weighted width summary of a per-point width profile.

    Parameters
    ----------
    width_profile_um
        1-D profile in micrometres, one width per row of ``path``.
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.

    Returns
    -------
    dict
        ``{"mean", "min", "max"}`` in micrometres. The mean is the
        trapezoidal integral of the profile over the path's cumulative chord
        length, summed left to right and divided by the total length (the
        first width when the total length is zero). Min and max are the
        sampled extrema, which are the extrema of the piecewise-linear
        profile.

    Raises
    ------
    ValueError
        On a profile that is not 1-D or is empty, a length mismatch with the
        path, a non-finite or negative width, a non-finite mean, or a path
        :func:`~ciliascope.numerics.geometry.path.cumulative_chord_length`
        rejects.
    """
    profile = np.ascontiguousarray(width_profile_um, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(f"width_profile_um must be 1-D, got shape {profile.shape}")
    array = as_path_array(path)
    n = profile.shape[0]
    if n == 0:
        raise ValueError("width profile is empty")
    if n != array.shape[0]:
        raise ValueError(
            f"width profile length {n} does not match path row count {array.shape[0]}"
        )
    values = profile.tolist()
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise ValueError(f"width profile contains a non-finite value at index {index}")
        if value < 0.0:
            raise ValueError(
                f"width profile contains a negative value {float_text(value)} at index {index}"
            )

    arclength = cumulative_chord_length(array)
    total_arclength = float(arclength[n - 1])
    if total_arclength > 0.0:
        with np.errstate(over="ignore", invalid="ignore"):
            terms = 0.5 * (profile[:-1] + profile[1:]) * (arclength[1:] - arclength[:-1])
            integral = float(np.cumsum(terms)[-1])
        mean = integral / total_arclength
    else:
        mean = values[0]
    if not math.isfinite(mean):
        raise ValueError("width_profile_um arclength-weighted mean must remain finite")
    return {"mean": mean, "min": min(values), "max": max(values)}


# ── Width along the path ───────────────────────────────────────────


def _nearest_background_distance(mask: np.ndarray, row: int, col: int) -> float:
    """Distance from a foreground pixel centre to the nearest background pixel centre.

    Expanding square-ring search: ring ``radius`` holds the pixels at
    Chebyshev distance ``radius``. Every pixel not yet visited lies at
    Chebyshev distance at least ``radius + 1``, hence at Euclidean distance at
    least ``radius + 1``, so the search stops once the best squared distance
    is at most ``(radius + 1)^2`` and the minimum is exact. Only in-bounds
    pixels count, as in ``scipy.ndimage.distance_transform_edt``. Squared
    distances are integer sums of squares, so the result is a correctly
    rounded square root of an exact integer.
    """
    rows, cols = mask.shape
    max_radius = max(rows, cols)
    best_sq = math.inf
    for radius in range(1, max_radius + 1):
        r_min, r_max = row - radius, row + radius
        c_min, c_max = col - radius, col + radius
        c_lo, c_hi = max(c_min, 0), min(c_max, cols - 1)
        r_lo, r_hi = max(r_min + 1, 0), min(r_max - 1, rows - 1)
        # Top and bottom rows of the ring over its full column span.
        for r in (r_min, r_max):
            if 0 <= r < rows and c_lo <= c_hi:
                background = np.flatnonzero(~mask[r, c_lo : c_hi + 1])
                if background.size:
                    d_col = background + (c_lo - col)
                    candidate = float(np.min((row - r) ** 2 + d_col * d_col))
                    if candidate < best_sq:
                        best_sq = candidate
        # Left and right columns over the ring's interior rows.
        for c in (c_min, c_max):
            if 0 <= c < cols and r_lo <= r_hi:
                background = np.flatnonzero(~mask[r_lo : r_hi + 1, c])
                if background.size:
                    d_row = background + (r_lo - row)
                    candidate = float(np.min(d_row * d_row + (col - c) ** 2))
                    if candidate < best_sq:
                        best_sq = candidate
        next_radius = radius + 1
        if math.isfinite(best_sq) and best_sq <= next_radius * next_radius:
            break
    return math.sqrt(best_sq)


def _interpolation_axis(value: float, length: int) -> tuple[int, int, float]:
    lower = int(math.floor(value))
    if lower + 1 >= length:
        return lower, lower, 0.0
    return lower, lower + 1, value - lower


def width_path_edt(path, mask, pixel_size_um: float) -> np.ndarray:
    """Local full width in micrometres at each point of a centerline path.

    Parameters
    ----------
    path
        ``(N, 2)`` float64 ``numpy.ndarray`` of ``(row, col)`` samples in
        pixels.
    mask
        2-D bool ``numpy.ndarray``, the foreground mask.
    pixel_size_um : float
        Pixel size in micrometres; positive and finite.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` float64 full widths in micrometres.

    Raises
    ------
    TypeError
        If ``path`` or ``mask`` is not a 2-D numpy array of the stated
        dtype.
    ValueError
        On a non-positive or non-finite pixel size, an empty path, a path
        without two columns, an empty mask, a mask with no foreground or no
        background, a non-finite coordinate, a sample outside the mask
        extent, a sample whose nearest lattice pixel is background, or a
        non-finite converted width. Points are checked in order, so the
        first offending point is named.

    Notes
    -----
    The foreground mask is a discrete image on the integer lattice. At each
    foreground lattice pixel the distance-transform radius is the distance
    from its centre to the nearest background pixel centre (the convention
    of ``scipy.ndimage.distance_transform_edt``, counting only in-bounds
    pixels); background pixels have radius 0. A continuous path sample takes
    the bilinear interpolation of that lattice field over its four
    surrounding pixels, and the reported full width is twice the sampled
    radius, converted to micrometres. The nearest lattice pixel of a sample
    is ``floor(value + 0.5)`` per axis, clamped to the last index. Lattice
    radii are computed exactly, only at the pixels the path touches.
    """
    if not isinstance(path, np.ndarray) or path.dtype != np.float64 or path.ndim != 2:
        raise TypeError("path must be a 2-D float64 numpy.ndarray")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        raise TypeError("mask must be a 2-D bool numpy.ndarray")
    pixel_size = validate_pixel_size_um(pixel_size_um)
    if path.shape[0] == 0:
        raise ValueError("path must contain at least one point")
    if path.shape[1] != 2:
        raise ValueError(f"path must have shape (N, 2), got {path.shape[1]} columns")
    rows, cols = mask.shape
    if rows == 0 or cols == 0:
        raise ValueError("mask must have non-zero row and column extent")
    if not mask.any():
        raise ValueError("mask must contain at least one foreground pixel")
    if mask.all():
        raise ValueError("mask must contain at least one background pixel")

    cache: dict[tuple[int, int], float] = {}

    def lattice_radius(r: int, c: int) -> float:
        key = (r, c)
        value = cache.get(key)
        if value is None:
            value = _nearest_background_distance(mask, r, c) if mask[r, c] else 0.0
            cache[key] = value
        return value

    out = np.empty(path.shape[0], dtype=np.float64)
    for index, (row, col) in enumerate(path.tolist()):
        if not math.isfinite(row):
            raise ValueError(
                f"path contains non-finite coordinate at point {index}, axis 0: {float_text(row)}"
            )
        if not math.isfinite(col):
            raise ValueError(
                f"path contains non-finite coordinate at point {index}, axis 1: {float_text(col)}"
            )
        if row < 0.0 or col < 0.0 or row > float(rows - 1) or col > float(cols - 1):
            raise ValueError(
                f"path point {index} at ({float_text(row)}, {float_text(col)}) "
                "lies outside the mask extent"
            )
        # Nearest lattice pixel: floor(value + 0.5), clamped to the last index.
        nearest_row = min(int(math.floor(row + 0.5)), rows - 1)
        nearest_col = min(int(math.floor(col + 0.5)), cols - 1)
        if not mask[nearest_row, nearest_col]:
            raise ValueError(
                f"path point {index} at ({float_text(row)}, {float_text(col)}) "
                "is not on the foreground mask"
            )
        r0, r1, row_t = _interpolation_axis(row, rows)
        c0, c1, col_t = _interpolation_axis(col, cols)
        v00 = lattice_radius(r0, c0)
        v01 = lattice_radius(r0, c1)
        v10 = lattice_radius(r1, c0)
        v11 = lattice_radius(r1, c1)
        top = v00 * (1.0 - col_t) + v01 * col_t
        bottom = v10 * (1.0 - col_t) + v11 * col_t
        radius_px = top * (1.0 - row_t) + bottom * row_t
        width_um = px_to_um(2.0 * radius_px, pixel_size)
        if not math.isfinite(width_um):
            raise ValueError(f"path point {index} width converted with pixel_size_um must remain finite")
        out[index] = width_um
    return out
