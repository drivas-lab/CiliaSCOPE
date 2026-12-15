"""Symmetric surface distance between a predicted and an annotated mask.

Two masks that agree on most of their area can still disagree about where
their edges lie, and for a structure two or three pixels across that
disagreement is the whole shape. Overlap ratios saturate long before edge
placement stops mattering, so boundary distances in micrometres are reported
alongside them.

Notes
-----
**What counts as the surface.** A surface pixel is a foreground pixel with
at least one background 4-neighbour. Positions outside the array count as
background, so an object running off the edge of the field of view is
closed along the cut. Both masks are cut in the same place, so the cut
contributes matched surface pixels at zero distance to each direction; this
lowers the reported averages on truncated objects, identically for every
method compared.

4-connectivity rather than 8 keeps the surface one pixel thick on a diagonal
edge. Under 8-connectivity every pixel of a diagonal run touches background at
a corner, which adds no information while weighting diagonal stretches more
heavily in the averages.

**The three reported distances.** Write ``d(a, B)`` for the Euclidean
distance from surface pixel ``a`` to the nearest pixel of surface ``B``, and
let ``A`` and ``B`` be the predicted and annotated surfaces.

- Average symmetric surface distance pools both directions and divides by
  the total number of surface pixels:
  ``(sum_a d(a, B) + sum_b d(b, A)) / (|A| + |B|)``. Pooling rather than
  averaging the two directional means weights each surface pixel equally, so
  a large object's boundary is not given the same total weight as a small
  one's. Each directional sum is taken left to right over the surface pixels
  in row-major order, and the two sums are then added.
- 95th-percentile Hausdorff distance is the larger of the two directional
  95th percentiles, ``max(P95{d(a, B)}, P95{d(b, A)})``, each percentile taken
  with linear interpolation between the two order statistics that bracket the
  rank. The directional maximum keeps the quantity a bound on both
  directions; pooling the two distance sets first would let a large
  well-matched surface dilute a small badly-placed one.
- Maximum symmetric surface distance is the true Hausdorff distance,
  ``max(max_a d(a, B), max_b d(b, A))``, reported so the outlier the 95th
  percentile suppresses stays visible.

Distances come from the exact distance transform in
:mod:`ciliascope.numerics.mask.morphology`, so a reported value is the
correctly rounded Euclidean distance rather than a chamfer approximation.

**When the distances do not exist.** A surface distance needs a surface on
both sides, and no substitute value is
correct when one is missing: zero would assert perfect agreement, and a large
sentinel would invent a magnitude the data does not contain. An empty mask on
either side raises ``ValueError`` naming that side, so the caller records the
field of view as unscorable rather than folding a number into an average.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics.mask._validation import bool_mask
from ciliascope.numerics.mask.morphology import euclidean_distance_transform
from ciliascope.numerics.summation import sequential_sum
from ciliascope.numerics.units import px_to_um, validate_pixel_size_um


def boundary_surface(mask) -> np.ndarray:
    """The one-pixel-thick inner boundary of a boolean mask.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    numpy.ndarray
        Boolean mask, ``True`` at foreground pixels with at least one of
        their four edge-sharing neighbours in the background. Neighbours
        outside the array count as background, which closes an object that
        runs off the edge of the image.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D.
    """
    array = bool_mask(mask)
    padded = np.pad(array, 1, mode="constant", constant_values=False)
    interior = (
        padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    return array & ~interior


def _directed_surface_distances(from_surface: np.ndarray, to_surface: np.ndarray) -> np.ndarray:
    """Pixel distances from every ``from_surface`` pixel to the nearest ``to_surface`` pixel.

    Row-major order over ``from_surface``. ``to_surface`` holds at least one
    pixel (the caller checks), so the distance transform's no-feature
    sentinel is unreachable here.
    """
    field = euclidean_distance_transform(to_surface)
    return field[from_surface]


def surface_distance_summary(predicted, reference, pixel_size_um: float) -> dict:
    """Symmetric surface distances in micrometres between two boolean masks.

    Definitions, pooling and percentile rule: the module Notes.

    Parameters
    ----------
    predicted
        2-D boolean predicted mask.
    reference
        2-D boolean annotated mask, the same shape as ``predicted``.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    dict
        ``average_symmetric_um`` (pooled over both directions),
        ``percentile95_hausdorff_um`` (the larger directional 95th
        percentile), ``maximum_symmetric_um`` (the true symmetric Hausdorff
        distance), and the surface pixel counts ``predicted_surface_px`` and
        ``reference_surface_px``.

    Raises
    ------
    TypeError
        If either mask is not boolean.
    ValueError
        If either mask is not 2-D, the masks differ in shape, either mask is
        empty, ``pixel_size_um`` is not finite and strictly positive, or a
        distance does not convert to a finite length.
    """
    predicted_mask = bool_mask(predicted, "predicted")
    reference_mask = bool_mask(reference, "reference")
    pixel_size = validate_pixel_size_um(pixel_size_um)
    if predicted_mask.shape != reference_mask.shape:
        raise ValueError(
            f"predicted mask shape {tuple(predicted_mask.shape)} does not match "
            f"annotated mask shape {tuple(reference_mask.shape)}"
        )

    predicted_surface = boundary_surface(predicted_mask)
    reference_surface = boundary_surface(reference_mask)
    predicted_surface_px = int(np.count_nonzero(predicted_surface))
    reference_surface_px = int(np.count_nonzero(reference_surface))
    if predicted_surface_px == 0:
        raise ValueError("predicted mask has no foreground, so no surface distance is defined")
    if reference_surface_px == 0:
        raise ValueError("annotated mask has no foreground, so no surface distance is defined")

    predicted_to_reference = _directed_surface_distances(predicted_surface, reference_surface)
    reference_to_predicted = _directed_surface_distances(reference_surface, predicted_surface)

    total = sequential_sum(predicted_to_reference, empty_sum=0.0) + sequential_sum(
        reference_to_predicted, empty_sum=0.0
    )
    average_px = total / float(predicted_surface_px + reference_surface_px)

    percentile95_px = max(
        float(np.percentile(predicted_to_reference, 95.0, method="linear")),
        float(np.percentile(reference_to_predicted, 95.0, method="linear")),
    )
    maximum_px = max(float(predicted_to_reference.max()), float(reference_to_predicted.max()))

    def to_um(value_px: float, quantity: str) -> float:
        value_um = px_to_um(value_px, pixel_size)
        if not math.isfinite(value_um):
            raise ValueError(f"{quantity} did not convert to a finite length")
        return value_um

    return {
        "average_symmetric_um": to_um(average_px, "average symmetric surface distance"),
        "percentile95_hausdorff_um": to_um(
            percentile95_px, "95th-percentile Hausdorff distance"
        ),
        "maximum_symmetric_um": to_um(maximum_px, "maximum symmetric surface distance"),
        "predicted_surface_px": predicted_surface_px,
        "reference_surface_px": reference_surface_px,
    }
