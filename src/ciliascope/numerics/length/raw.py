"""Raw rasterized Euclidean chord-sum length.

This is a known-biased baseline on pixelated paths: rasterization inflates a
chord sum relative to the underlying smooth curve, so a smoothed estimator
should be preferred for any reported physical length. It exists so the
comparison of length estimators can report the baseline on identical
fixtures.
"""

from __future__ import annotations

from ciliascope.numerics.geometry.path import as_path_array, cumulative_chord_length
from ciliascope.numerics.length.chord import endpoint_chord_px, length_px_to_um, length_scalars
from ciliascope.numerics.units import validate_pixel_size_um


def length_raw_chord_with_endpoint_chord(path, pixel_size_um: float) -> tuple[float, float]:
    """Raw chord-sum arclength and endpoint chord of a path, both in micrometres.

    One step is 1 px for rook neighbours and ``sqrt(2)`` px for diagonal
    neighbours. This estimator does not smooth, so "its own curve" is the
    raw polyline the caller supplied and both quantities read directly off
    it.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    arclength_um : float
        Chord-sum length.
    chord_um : float
        Endpoint chord.

    Raises
    ------
    ValueError
        On a non-positive or non-finite pixel size, a wrong column count,
        fewer than two points, a non-finite coordinate, or a non-finite
        result.
    """
    array = as_path_array(path)
    cl = cumulative_chord_length(array)
    n = cl.shape[0]
    if n < 2:
        raise ValueError("raw length requires at least two points")
    arclength_um = length_px_to_um(float(cl[n - 1]), pixel_size_um)
    chord_um = length_px_to_um(endpoint_chord_px(array), pixel_size_um)
    return arclength_um, chord_um


def length_raw_chord(path, pixel_size_um: float) -> dict:
    """Raw Euclidean chord-sum length of a rasterized ``(N, 2)`` ``(row, col)`` path.

    Parameters
    ----------
    path
        ``(N, 2)`` ``(row, col)`` path in pixels.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    dict
        ``{"length_um": float, "straightness_dimensionless": float}``, where
        straightness is the endpoint chord of the same raw polyline divided
        by its arclength.

    Raises
    ------
    ValueError
        On a non-positive or non-finite pixel size, a wrong column count,
        fewer than two points, a non-finite coordinate, or a zero arclength
        (straightness undefined).
    """
    array = as_path_array(path)
    pixel_size = validate_pixel_size_um(pixel_size_um)
    arclength_um, chord_um = length_raw_chord_with_endpoint_chord(array, pixel_size)
    return length_scalars(arclength_um, chord_um)
