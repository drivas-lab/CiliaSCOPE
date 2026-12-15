"""Basal-body point suggestion from a centrosome-marker channel.

:func:`diagnose_basal_body_channel` turns a centrosome-marker channel into one
candidate basal-body point for a single cilium. The output is a *predicted*
review record for the annotator, not reviewed basal-body truth.

Notes
-----
The recipe dilates the cilium footprint by a disk, restricts the marker
channel to that neighbourhood, selects an Otsu threshold over the positive
restricted intensities, labels the thresholded components, sizes each
component against its support-fraction half-peak region, and ranks the
surviving component centroids by distance to the cilium's two principal-axis
extreme pixels under a physical distance cap.

The recipe composes the mask primitives in :mod:`ciliascope.numerics.mask`:
disk dilation, Otsu thresholding, 4-connected component labelling, and the
component centroid and principal-axis eigenvector. The distance cap is
converted from micrometres to pixels with
:func:`ciliascope.numerics.units.um_to_px`.

Intensity arithmetic runs in float64 whatever the marker channel's storage
type, so neither the Otsu threshold nor the half-peak support count inherits
the precision of a 32-bit array.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.geometry import euclidean_sq
from ciliascope.numerics.summation import sequential_sum
from ciliascope.numerics.intensity._validation import bounded_integer
from ciliascope.numerics.mask.connected_components import label
from ciliascope.numerics.mask.morphology import binary_dilate
from ciliascope.numerics.mask.shape_descriptors import (
    component_centroid,
    principal_axis_unit_vector,
)
from ciliascope.numerics.mask.threshold import threshold_otsu
from ciliascope.numerics.units import (
    um_to_px,
    validate_finite_um,
    validate_pixel_size_um,
)

#: The number of histogram bins scikit-image's ``threshold_otsu`` defaults to
#: and the basal-body recipe always uses.
OTSU_BINS = 256

# Miss-reason codes. They are stable strings so a summary can bucket misses
# without re-running the recipe.
CILIUM_MISSING = "cilium_missing"
NO_PERICENTRIN_SIGNAL = "no_pericentrin_signal"
NO_LOCAL_PERICENTRIN_SIGNAL = "no_local_pericentrin_signal"
FLAT_LOCAL_PERICENTRIN_SIGNAL = "flat_local_pericentrin_signal"
NO_THRESHOLDED_PERICENTRIN = "no_thresholded_pericentrin"
PERICENTRIN_COMPONENT_TOO_LARGE = "pericentrin_component_too_large"
PERICENTRIN_COMPONENT_TOO_SMALL = "pericentrin_component_too_small"
NO_NEARBY_PERICENTRIN_COMPONENT = "no_nearby_pericentrin_component"
OUTSIDE_DISTANCE_CAP = "outside_distance_cap"

# numpy.isclose tolerances, so the tied-extreme grouping of the endpoint
# selection matches numpy's.
_ISCLOSE_ATOL = 1e-8
_ISCLOSE_RTOL = 1e-5


def _miss(reason: str) -> dict:
    return {"point": None, "reason": reason}


def _lexicographic_first_at(
    points: list[tuple[float, float]], projections: list[float], reference: float
) -> tuple[float, float]:
    """The lexicographically first ``(row, col)`` point whose projection is close to ``reference``.

    Closeness is numpy's ``isclose``: ``|a - b| <= atol + rtol * |b|`` with
    ``atol = 1e-8``, ``rtol = 1e-5``.
    """
    tolerance = _ISCLOSE_ATOL + _ISCLOSE_RTOL * abs(reference)
    best = None
    for point, projection in zip(points, projections):
        if abs(projection - reference) <= tolerance:
            if best is None or point[0] < best[0] or (point[0] == best[0] and point[1] < best[1]):
                best = point
    if best is None:
        raise AssertionError("the reference projection is one of the projections")
    return best


def mask_extremes(pixels: list[tuple[int, int]]) -> list[tuple[float, float]]:
    """The two principal-axis extreme pixels of a region, as ``(row, col)``.

    Parameters
    ----------
    pixels : list of tuple of int
        Non-empty list of the region's ``(row, col)`` pixel coordinates.

    Returns
    -------
    list of tuple of float
        The pixel at the minimum and the pixel at the maximum of the
        projection; a one-pixel region returns that pixel twice.

    Raises
    ------
    ValueError
        As :func:`ciliascope.numerics.mask.shape_descriptors.principal_axis_unit_vector`.

    Notes
    -----
    Every pixel is projected onto the dominant covariance eigenvector
    (:func:`ciliascope.numerics.mask.shape_descriptors.principal_axis_unit_vector`)
    and the lexicographically first pixel at each extreme of the projection
    is taken. A projection counts as at an extreme under numpy's ``isclose``,
    ``|a - b| <= 1e-8 + 1e-5 * |b|``. The eigenvector sign is irrelevant:
    flipping it swaps which extreme is "min" and which is "max" but yields
    the same endpoint set.
    """
    if len(pixels) == 1:
        point = (float(pixels[0][0]), float(pixels[0][1]))
        return [point, point]
    points = [(float(row), float(col)) for row, col in pixels]
    axis_row, axis_col = principal_axis_unit_vector(points)
    projections = [row * axis_row + col * axis_col for row, col in points]
    projection_min = math.inf
    projection_max = -math.inf
    for projection in projections:
        if projection < projection_min:
            projection_min = projection
        if projection > projection_max:
            projection_max = projection
    return [
        _lexicographic_first_at(points, projections, projection_min),
        _lexicographic_first_at(points, projections, projection_max),
    ]


def _rank_key(min_distance: float, area: int, max_intensity: float, mean_intensity: float, centroid):
    """Sort key minimised by the ranking.

    Smaller distance wins; then larger support area, larger peak, larger
    mean; then the lexicographically smaller centroid.
    """
    return (min_distance, -area, -max_intensity, -mean_intensity, centroid[0], centroid[1])


def diagnose_basal_body_channel(
    cilium_mask,
    cilium_id: int,
    centrosome_channel,
    pixel_size_um: float,
    max_distance_um: float,
    dilation_radius_px: int,
    component_support_fraction: float,
    component_min_support_px: int,
    component_max_support_px: int,
) -> dict:
    """Suggest a basal-body point for one cilium, or report why none was found.

    Parameters
    ----------
    cilium_mask
        2-D int64 instance-label image.
    cilium_id : int
        The cilium's label.
    centrosome_channel
        2-D float64 marker channel of the same shape. NaN and non-positive
        intensities do not enter the positive-signal histogram.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    max_distance_um : float
        Cap on the centroid's distance to the nearer cilium endpoint, in
        micrometres.
    dilation_radius_px : int
        Disk radius of the search neighbourhood around the cilium, in pixels.
    component_support_fraction : float
        Fraction in ``(0, 1]`` of a component's thresholded peak; the
        component's support is the number of pixels of its positive-signal
        focus at or above that fraction of the peak.
    component_min_support_px : int
        Smallest accepted support, in pixels.
    component_max_support_px : int
        Largest accepted support, in pixels.

    Returns
    -------
    dict
        ``{"point": (row, col) or None, "reason": code or None}``; the point
        is in full-image pixel coordinates, the reason one of the miss codes
        defined in this module.

    Raises
    ------
    TypeError
        If ``cilium_mask`` is not 2-D int64, ``centrosome_channel`` is not
        2-D float64, or an integer argument is a bool or lacks the integer
        protocol.
    ValueError
        On an invalid pixel size, a non-finite or non-positive
        ``max_distance_um``, a support fraction outside ``(0, 1]``, an
        out-of-range radius or support bound, a channel/label shape mismatch,
        or an infinite positive marker intensity inside the neighbourhood
        (the Otsu threshold is then undefined).

    Notes
    -----
    The Otsu threshold uses :data:`OTSU_BINS` bins over the positive
    restricted intensities; components are 4-connected. A component's mean
    intensity is a left-to-right sum over its pixels in raster order divided
    by its pixel count. Candidates within the cap are ranked by smaller
    distance to the nearer endpoint, then larger support area, larger peak,
    larger mean, and finally the lexicographically smaller centroid. When no
    candidate survives the size bounds, a too-large component is reported in
    preference to a too-small one.
    """
    if not (isinstance(cilium_mask, np.ndarray) and cilium_mask.ndim == 2 and cilium_mask.dtype == np.int64):
        raise TypeError("cilium_mask must be an int64 numpy.ndarray with shape (H, W)")
    if not (
        isinstance(centrosome_channel, np.ndarray)
        and centrosome_channel.ndim == 2
        and centrosome_channel.dtype == np.float64
    ):
        raise TypeError("centrosome_channel must be a float64 numpy.ndarray with shape (H, W)")
    cilium_id = bounded_integer(cilium_id, "cilium_id", -(2**63), 2**63 - 1)
    radius = bounded_integer(dilation_radius_px, "dilation_radius_px", 0, 2**32 - 1)
    min_support = bounded_integer(
        component_min_support_px, "component_min_support_px", 0, np.iinfo(np.uintp).max
    )
    max_support = bounded_integer(
        component_max_support_px, "component_max_support_px", 0, np.iinfo(np.uintp).max
    )
    if cilium_mask.shape != centrosome_channel.shape:
        raise ValueError("centrosome_channel shape must match cilium_mask shape")
    support_fraction = float(component_support_fraction)
    # `not (0 < f <= 1)` also rejects NaN, which would otherwise compare false
    # against every pixel and report an empty focus.
    if not (0.0 < support_fraction <= 1.0):
        raise ValueError(
            f"component_support_fraction must satisfy 0 < f <= 1, got {component_support_fraction!r}"
        )
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    max_distance_um = validate_finite_um(max_distance_um, "max_distance_um")
    # `not (x > 0)` also rejects NaN.
    if not max_distance_um > 0.0:
        raise ValueError("max_distance_um must be a positive finite number")

    # Cilium pixels in raster order.
    cilium_rows, cilium_cols = np.nonzero(cilium_mask == cilium_id)
    if cilium_rows.size == 0:
        return _miss(CILIUM_MISSING)
    if not np.any(centrosome_channel > 0.0):
        return _miss(NO_PERICENTRIN_SIGNAL)

    # Crop the cilium bounding box padded by the dilation radius, clamped to
    # the image, so a disk-radius neighbourhood can reach marker signal just
    # outside the cilium footprint.
    rows, cols = cilium_mask.shape
    min_row = max(int(cilium_rows.min()) - radius, 0)
    min_col = max(int(cilium_cols.min()) - radius, 0)
    max_row = min(int(cilium_rows.max()) + radius + 1, rows)
    max_col = min(int(cilium_cols.max()) + radius + 1, cols)

    cilium_crop = cilium_mask[min_row:max_row, min_col:max_col] == cilium_id
    neighborhood = binary_dilate(cilium_crop, radius)
    marker_crop = centrosome_channel[min_row:max_row, min_col:max_col]
    restricted = np.where(neighborhood, marker_crop, 0.0)
    restricted_positive = restricted > 0.0
    if not restricted_positive.any():
        return _miss(NO_LOCAL_PERICENTRIN_SIGNAL)

    positives = restricted[restricted_positive]
    # NaN fails the positive test, so a non-finite positive is an infinity.
    if not np.all(np.isfinite(positives)):
        raise ValueError(
            "centrosome_channel has a non-finite intensity within the cilium "
            "neighborhood, so the Otsu threshold is undefined"
        )
    if positives.size < 2 or float(positives.max()) == float(positives.min()):
        return _miss(FLAT_LOCAL_PERICENTRIN_SIGNAL)
    threshold = threshold_otsu(positives, OTSU_BINS)

    # raw_labels groups the full positive-signal field (before thresholding)
    # so a thresholded fragment's half-peak support is measured over its
    # whole connected focus. 4-connectivity, scipy.ndimage.label's default.
    raw_labels, _ = label(restricted_positive, 4)
    binary = (restricted >= threshold) & restricted_positive
    if not binary.any():
        return _miss(NO_THRESHOLDED_PERICENTRIN)
    labels, n_components = label(binary, 4)
    if n_components == 0:
        return _miss(NO_THRESHOLDED_PERICENTRIN)

    candidates = []
    saw_small = False
    saw_large = False
    for component in range(1, n_components + 1):
        comp_rows, comp_cols = np.nonzero(labels == component)
        component_values = marker_crop[comp_rows, comp_cols]
        raw_ids = raw_labels[comp_rows, comp_cols]
        raw_ids = raw_ids[raw_ids > 0]
        if raw_ids.size == 0:
            area = int(comp_rows.size)
        else:
            peak_intensity = -math.inf
            for value in component_values.tolist():
                if value > peak_intensity:
                    peak_intensity = value
            support_threshold = support_fraction * peak_intensity
            in_focus = np.isin(raw_labels, np.unique(raw_ids))
            area = int(np.count_nonzero(in_focus & (marker_crop >= support_threshold)))

        if area < min_support:
            saw_small = True
            continue
        if area > max_support:
            saw_large = True
            continue

        centroid_row, centroid_col = component_centroid(zip(comp_rows.tolist(), comp_cols.tolist()))
        centroid = (centroid_row + float(min_row), centroid_col + float(min_col))
        mean_intensity = sequential_sum(component_values) / float(component_values.size)
        if not math.isfinite(mean_intensity):
            raise ValueError("centrosome_channel component mean produced a non-finite intensity")
        max_intensity = -math.inf
        for value in component_values.tolist():
            if value > max_intensity:
                max_intensity = value
        candidates.append((centroid, area, mean_intensity, max_intensity))

    if not candidates:
        if saw_large:
            return _miss(PERICENTRIN_COMPONENT_TOO_LARGE)
        if saw_small:
            return _miss(PERICENTRIN_COMPONENT_TOO_SMALL)
        return _miss(NO_NEARBY_PERICENTRIN_COMPONENT)

    endpoints = mask_extremes(list(zip(cilium_rows.tolist(), cilium_cols.tolist())))
    cap_px = um_to_px(max_distance_um, pixel_size_um)

    best_key = None
    best_point = None
    for centroid, area, mean_intensity, max_intensity in candidates:
        # min over squared distances, one sqrt: identical to the min of the
        # square roots because sqrt is monotone and correctly rounded.
        min_sq = math.inf
        for endpoint_row, endpoint_col in endpoints:
            sq = euclidean_sq(endpoint_row - centroid[0], endpoint_col - centroid[1])
            if sq < min_sq:
                min_sq = sq
        min_distance = math.sqrt(min_sq)
        if min_distance > cap_px:
            continue
        key = _rank_key(min_distance, area, max_intensity, mean_intensity, centroid)
        if best_key is None or key < best_key:
            best_key = key
            best_point = centroid

    if best_point is None:
        return _miss(OUTSIDE_DISTANCE_CAP)
    return {"point": best_point, "reason": None}
