"""Per-cilium local background sampled on an annulus around the cilium mask.

Notes
-----
The sample is the set of pixels that lie outside every labelled cilium and
outside the optional nucleus exclusion mask, whose distance from the current
cilium's mask boundary lies in ``[separation_band, outer_radius]``. Pixels
within ``separation_band`` micrometres of the boundary are dropped to clear
the diffraction-limited PSF skirt; pixels beyond ``outer_radius`` micrometres
are dropped so the sample tracks local illumination rather than whole-field
shading. The retained pixel values are reduced to a median, the robust
estimator preferred by SExtractor LOCAL and by the cilia-microscopy
literature for a per-instance background.

Distance uses the square-union model: each mask pixel is a closed unit
square, and the distance from a non-mask pixel centre to the cilium is the
smallest distance to an exposed face of those squares
(:func:`ciliascope.numerics.geometry.boundary_faces`), in pixels, compared
with the radii converted to pixels at the caller's pixel size. The sampler
requires ``inner_radius == separation_band``, so the annulus starts exactly
where the separation band ends.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry import boundary_faces, points_to_faces_distance_sq
from ciliascope.numerics.intensity._validation import bounded_integer
from ciliascope.numerics.intensity.profile import float_image
from ciliascope.numerics.units import (
    um_to_px,
    validate_finite_um,
    validate_pixel_size_um,
)

#: Largest accepted difference between ``inner_radius_um`` and
#: ``separation_band_um``: the two are one physical radius entered twice, so
#: this is an absolute acceptance allowance, not an estimate of float error.
#: The calibration compares a decimal-to-float conversion followed by a
#: round trip through pixels with exact decimal values at
#: radii {0.1, 0.2, 0.3, 1.0} um and pixel sizes {0.05, 0.09, 0.2, 1.0}
#: um/px. Its largest error is 1.1102230246251565e-16 um; the allowance is
#: conservative and does not define the error of arbitrary radii or scales.
INNER_SEPARATION_TOLERANCE_UM = 1e-12


def _validate_annulus_geometry(
    inner_um: float, outer_um: float, separation_um: float, min_pixels: int
) -> None:
    for field, value in (
        ("inner_radius_um", inner_um),
        ("outer_radius_um", outer_um),
        ("separation_band_um", separation_um),
    ):
        if value < 0.0:
            raise ValueError(f"{field} must be non-negative, got {float_text(value)}")
    if abs(inner_um - separation_um) > INNER_SEPARATION_TOLERANCE_UM:
        raise ValueError(
            "inner_radius_um must equal separation_band_um; got "
            f"inner={float_text(inner_um)} sep={float_text(separation_um)}"
        )
    if outer_um < inner_um:
        raise ValueError(
            "outer_radius_um must be >= inner_radius_um; got "
            f"outer={float_text(outer_um)} inner={float_text(inner_um)}"
        )
    if min_pixels == 0:
        raise ValueError("min_pixels_for_valid_background must be positive, got 0")


def _sample_result(
    samples: np.ndarray, inner_um: float, outer_um: float, separation_um: float, min_pixels: int
) -> dict:
    n = int(samples.size)
    result = {
        "median_au": math.nan,
        "n_pixels_sampled": n,
        "inner_radius_um_actual": inner_um,
        "outer_radius_um_actual": outer_um,
        "separation_band_um_actual": separation_um,
    }
    if n == 0:
        # No pixel survived geometry plus exclusion: distinguished from too few
        # so a diagnostic can tell edge-of-frame from neighbour crowding.
        result["status"] = "annulus_entirely_excluded"
        return result
    if n < min_pixels:
        result["status"] = "insufficient_pixels"
        return result
    ordered = np.sort(samples)
    if n % 2 == 1:
        median = float(ordered[n // 2])
    else:
        median = 0.5 * (float(ordered[n // 2 - 1]) + float(ordered[n // 2]))
    if not math.isfinite(median):
        raise ValueError("background median produced a non-finite value")
    result["median_au"] = median
    result["status"] = "ok"
    return result


def background_annulus_median_for_label(
    image,
    cilium_label_mask,
    current_label: int,
    nucleus_exclusion_mask,
    pixel_size_um: float,
    inner_radius_um: float,
    outer_radius_um: float,
    separation_band_um: float,
    min_pixels_for_valid_background: int,
) -> dict:
    """Median of the background annulus around one labelled cilium.

    Annulus definition and distance model: the module Notes.

    Parameters
    ----------
    image
        2-D float32 or float64 array in detector units.
    cilium_label_mask
        2-D int64 instance-label image (0 background, positive labels).
        Every nonzero label other than ``current_label`` is excluded from
        the sample.
    current_label : int
        Label of the cilium under measurement.
    nucleus_exclusion_mask
        Optional 2-D boolean mask of pixels excluded from the sample, or
        ``None``.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    inner_radius_um : float
        Inner annulus radius in micrometres; must equal
        ``separation_band_um`` within :data:`INNER_SEPARATION_TOLERANCE_UM`.
    outer_radius_um : float
        Outer annulus radius in micrometres.
    separation_band_um : float
        Width in micrometres of the band next to the boundary that is
        dropped.
    min_pixels_for_valid_background : int
        Pixel count below which the median is judged too noisy to report.

    Returns
    -------
    dict
        ``median_au``, ``n_pixels_sampled``, ``inner_radius_um_actual``,
        ``outer_radius_um_actual``, ``separation_band_um_actual`` (the radii
        echoed verbatim, so the CSV row records the geometry the median was
        taken over) and ``status``: ``"ok"``, ``"insufficient_pixels"``
        (median NaN) or ``"annulus_entirely_excluded"`` (no pixel survived;
        median NaN).

    Raises
    ------
    TypeError
        If ``cilium_label_mask`` is not a 2-D int64 array,
        ``nucleus_exclusion_mask`` is neither ``None`` nor a 2-D boolean
        array, or ``current_label`` or ``min_pixels_for_valid_background``
        is a bool or not an integer.
    ValueError
        On an image that is not 2-D float32 or float64, a shape mismatch, an
        invalid pixel size or radius, ``inner_radius_um != separation_band_um``
        beyond 1e-12 um, ``outer < inner``, a zero pixel floor, a non-finite
        image value, a non-positive or absent ``current_label``, or a
        negative label.

    Notes
    -----
    The median is the middle order statistic for an odd count and
    ``0.5 * (lower + upper)`` of the two middle order statistics for an even
    count.

    Only the neighbourhood that can hold an annulus pixel is evaluated: the
    cilium's bounding box widened by the outer and separation radii plus one
    pixel. Every face lies within half a pixel of that box's cilium pixels, so
    a pixel outside it is farther than the outer radius from every face.
    """
    if not (
        isinstance(cilium_label_mask, np.ndarray)
        and cilium_label_mask.ndim == 2
        and cilium_label_mask.dtype == np.int64
    ):
        raise TypeError("cilium_label_mask must be an int64 numpy.ndarray with shape (H, W)")
    if nucleus_exclusion_mask is not None and not (
        isinstance(nucleus_exclusion_mask, np.ndarray)
        and nucleus_exclusion_mask.ndim == 2
        and nucleus_exclusion_mask.dtype == np.bool_
    ):
        raise TypeError("nucleus_exclusion_mask must be a bool numpy.ndarray with shape (H, W)")
    min_pixels = bounded_integer(
        min_pixels_for_valid_background, "min_pixels_for_valid_background", 0, np.iinfo(np.uintp).max
    )
    image = float_image(image)

    if image.shape != cilium_label_mask.shape:
        raise ValueError(
            f"cilium_label_mask shape {cilium_label_mask.shape} must equal image shape {image.shape}"
        )
    if nucleus_exclusion_mask is not None and image.shape != nucleus_exclusion_mask.shape:
        raise ValueError(
            f"nucleus_exclusion_mask shape {nucleus_exclusion_mask.shape} must equal image "
            f"shape {image.shape}"
        )
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    inner_um = validate_finite_um(inner_radius_um, "inner_radius_um")
    outer_um = validate_finite_um(outer_radius_um, "outer_radius_um")
    separation_um = validate_finite_um(separation_band_um, "separation_band_um")

    current_label = bounded_integer(current_label, "current_label", -(2**63), 2**63 - 1)
    if current_label <= 0:
        raise ValueError(f"current_label must be positive, got {current_label}")
    _validate_annulus_geometry(inner_um, outer_um, separation_um, min_pixels)
    bad = np.argwhere(~np.isfinite(image))
    if bad.size:
        row, col = (int(v) for v in bad[0])
        raise ValueError(
            f"image contains non-finite intensity at row {row}, col {col}: "
            f"{float_text(float(image[row, col]))}"
        )
    negative = np.argwhere(cilium_label_mask < 0)
    if negative.size:
        row, col = (int(v) for v in negative[0])
        raise ValueError(
            f"label mask contains negative label at row {row}, col {col}: "
            f"{int(cilium_label_mask[row, col])}"
        )
    current = cilium_label_mask == current_label
    rows_any = np.flatnonzero(current.any(axis=1))
    if rows_any.size == 0:
        raise ValueError(f"current_label {current_label} is absent from the label mask")
    cols_any = np.flatnonzero(current.any(axis=0))

    separation_px = um_to_px(separation_um, pixel_size_um)
    lower_px = max(separation_px, um_to_px(inner_um, pixel_size_um))
    outer_px = um_to_px(outer_um, pixel_size_um)

    height, width = image.shape
    margin = int(math.ceil(outer_px + separation_px)) + 1
    r0 = max(0, int(rows_any[0]) - margin)
    r1 = min(height, int(rows_any[-1]) + margin + 1)
    c0 = max(0, int(cols_any[0]) - margin)
    c1 = min(width, int(cols_any[-1]) + margin + 1)

    faces = boundary_faces(current[r0:r1, c0:c1])
    keep = cilium_label_mask[r0:r1, c0:c1] == 0
    if nucleus_exclusion_mask is not None:
        keep &= ~nucleus_exclusion_mask[r0:r1, c0:c1]
    cand_r, cand_c = np.nonzero(keep)
    # Pixel centres and faces share the crop's coordinate frame; the
    # distances are translation-invariant and exact on the half-integer grid.
    best_sq = points_to_faces_distance_sq(cand_r, cand_c, faces)
    distance_px = np.sqrt(best_sq)
    inside = np.isfinite(best_sq) & (distance_px >= lower_px) & (distance_px <= outer_px)
    samples = image[r0:r1, c0:c1][cand_r[inside], cand_c[inside]]
    return _sample_result(samples, inner_um, outer_um, separation_um, min_pixels)
