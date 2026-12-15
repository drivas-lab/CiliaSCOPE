"""Otsu threshold selection over a set of intensity values.

:func:`threshold_otsu` reproduces ``skimage.filters.threshold_otsu`` for a
one-dimensional set of floating-point values: the threshold that maximises
the between-class variance of the two classes it separates.

Notes
-----
The procedure, as in the scikit-image 0.26 source:

1. Histogram the values into ``nbins`` equal-width bins spanning
   ``[min, max]``, matching ``numpy.histogram(values, bins=nbins,
   range=(min, max))``. The bin centres are the midpoints of the bin edges
   produced by ``numpy.linspace(min, max, nbins + 1)``.
2. For every split between bin ``i`` and bin ``i + 1``, form the inter-class
   variance ``w1*w2*(m1 - m2)**2``, where ``w1``, ``w2`` are the cumulative
   counts below and above the split and ``m1``, ``m2`` the corresponding
   class means.
3. Return the centre of the bin at the split that maximises the inter-class
   variance (first maximum on ties, matching ``numpy.argmax``).

Because the histogram range is ``[min, max]``, the first and last bins always
carry at least one value, so the cumulative counts are never zero and the
class means are always finite.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.mask.connected_components import _nonnegative_integer

_INVALID_INPUT = "threshold_otsu requires a non-empty set of finite values and nbins >= 1"


def _histogram_uniform(values: np.ndarray, nbins: int, minimum: float, maximum: float):
    """Counts and bin centres of ``nbins`` equal-width bins over ``[minimum, maximum]``.

    Bin assignment is ``numpy.histogram``'s: the float bin index is
    truncated toward zero, then corrected by one bin where floating-point
    rounding put a value on the wrong side of a bin edge.
    """
    n = nbins
    step = (maximum - minimum) / n
    # Edges as numpy.linspace(minimum, maximum, n + 1) computes them:
    # edge_k = minimum + k*step, with the final edge pinned to maximum.
    edges = minimum + np.arange(n + 1, dtype=np.float64) * step
    edges[n] = maximum

    norm = n / (maximum - minimum)
    # Every value is >= minimum, so the product is non-negative and the
    # integer cast truncates toward zero.
    index = ((values - minimum) * norm).astype(np.int64)
    index[index == n] = n - 1
    below_edge = values < edges[index]
    above_edge = (
        ~below_edge & (index != n - 1) & (values >= edges[np.minimum(index + 1, n)])
    )
    index = index - below_edge.astype(np.int64) + above_edge.astype(np.int64)
    counts = np.bincount(index, minlength=n).astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return counts, centers


def _otsu_threshold_from_histogram(counts: np.ndarray, centers: np.ndarray) -> float:
    """Centre of the bin at the split maximising the inter-class variance."""
    n = counts.size
    # Running sums accumulate left to right (and right to left for the
    # classes above a split); np.cumsum is sequential, not pairwise.
    weight_below = np.cumsum(counts)
    weight_above = np.cumsum(counts[::-1])[::-1]
    intensity_mass = counts * centers
    mean_below = np.cumsum(intensity_mass) / weight_below
    mean_above = np.cumsum(intensity_mass[::-1])[::-1] / weight_above
    if n < 2:
        return float(centers[0])

    # scikit-image carries the cumulative weights as float32 and evaluates
    # `(weight1 * weight2) * (mean1 - mean2) ** 2`, forming the weight product
    # in float32 and multiplying last. Reproducing that grouping and that one
    # float32 step keeps the argmax identical on flat variance plateaus, where
    # a 1-ULP difference selects a neighbouring bin. The cumulative weights are
    # exact integers for any realistic pixel count, so the weight product is
    # the only float32 step that matters.
    weight_product = (
        weight_below[:-1].astype(np.float32) * weight_above[1:].astype(np.float32)
    ).astype(np.float64)
    mean_difference = mean_below[:-1] - mean_above[1:]
    variance = weight_product * (mean_difference * mean_difference)
    # The class weights are non-zero and the means finite, so no variance is
    # NaN and argmax returns the first maximum.
    best_index = int(np.argmax(variance))
    return float(centers[best_index])


def threshold_otsu(values, nbins: int = 256) -> float:
    """Otsu threshold of a 1-D set of intensity values using ``nbins`` histogram bins.

    Procedure and tie rule: the module Notes.

    Parameters
    ----------
    values
        1-D array-like of finite intensity values.
    nbins : int
        Number of equal-width histogram bins over ``[min, max]``.

    Returns
    -------
    float
        Centre of the bin at the split maximising the between-class
        variance. When every value is identical the threshold is that value,
        matching scikit-image's single-intensity short-circuit.

    Raises
    ------
    TypeError
        If ``nbins`` is a bool or not an integer.
    ValueError
        If ``values`` is not 1-D, is empty or holds a non-finite value,
        ``nbins`` is below one, or the histogram range, class moments or
        threshold do not stay finite.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"values must be a 1-D array, got shape {array.shape}")
    nbins = _nonnegative_integer(nbins, "nbins")
    if array.size == 0 or nbins < 1 or not np.isfinite(array).all():
        raise ValueError(_INVALID_INPUT)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum <= minimum:
        # A single distinct intensity; scikit-image returns that value.
        return minimum
    if not np.isfinite(maximum - minimum):
        raise ValueError("values histogram range must remain finite")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            counts, centers = _histogram_uniform(array, nbins, minimum, maximum)
            threshold = _otsu_threshold_from_histogram(counts, centers)
    except FloatingPointError:
        raise ValueError("values histogram and class moments must remain finite") from None
    if not np.isfinite(threshold):
        raise ValueError("values threshold must remain finite")
    return threshold
