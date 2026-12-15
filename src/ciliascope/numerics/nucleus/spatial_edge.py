"""Field-of-view edge correction for the two spatial nucleus quantities.

Both the per-nucleus nearest-neighbour distance and the local nucleus count
within a radius depend on where the *other* nuclei are, including nuclei
outside the imaged field. Neighbours past the frame are unobserved, so an
uncorrected neighbour distance reads high and an uncorrected local count
reads low. Excluding edge-touching nuclei does not repair either one: a
nucleus wholly inside the frame can still have its true nearest neighbour
just outside it. The local count gets a per-nucleus border rule
(:func:`local_count_border_verdicts`); the neighbour distance gets a
Kaplan-Meier mean over the field
(:func:`kaplan_meier_mean_nearest_neighbour_um`). Invalid input raises
``ValueError`` (``TypeError`` for an array of the wrong dtype or rank).

Notes
-----
The two quantities do not admit the same treatment.

The **local count** does admit an exact rule. If a nucleus centroid lies at
least ``radius`` from the frame boundary, the disc of that radius is
contained in the imaged field, so every nucleus that would be counted is
visible and the observed count equals the count a wider field would have
produced. This is an identity per nucleus, not a statement about averages,
and the selection depends only on position, never on the count itself.

The **neighbour distance** admits no per-nucleus rule that is both exact and
independent of the measured value. The natural-looking condition
``neighbour distance <= boundary distance`` does identify exactly the nuclei
whose distance is correct, but it selects on the value being measured: it
discards precisely the large distances, so averaging the survivors
understates the mean. That condition is a censoring indicator, not a row
filter: it marks an observation complete, and the estimator that consumes
it is a survival curve over the censored pairs. The mean is therefore a
property of the field rather than of any one nucleus.

The censoring construction follows the reference implementation in
``spatstat.explore``, whose ``Gest`` forms the observation as
``o <- pmin(nnd, bdry)`` and the completeness indicator as
``d <- (nnd <= bdry)`` before handing both to the product-limit estimator.

The border rule for the local count departs from that source at one point.
``spatstat.explore``'s border-corrected ``K`` runs through the C engine in
``src/Kborder.h``, which increments its denominator only for distances
strictly below a nucleus's boundary distance (it takes the largest integer
strictly less than ``b[i]/dt``), so a nucleus exactly one radius from the
frame is excluded there. (Its R-level ``Kount`` helper does use the
non-strict ``dIJ <= bI``, but that helper serves the reduced-sample path,
not the border correction ``Kest`` calls.) The rule here admits that
nucleus, because a centroid exactly ``radius`` from the frame encloses its
whole closed counting disc and so observes every neighbour it would count.
The two rules differ only at exact equality.

Boundary distance itself is
:func:`ciliascope.numerics.nucleus.geometry.distance_to_image_edge_um`, which
places the frame at the outer pixel *extents* rather than the outer pixel
centres, so a centroid on the outermost pixel row is half a pixel from the
border rather than zero.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ciliascope.numerics._text import float_text
from ciliascope.numerics.units import validate_finite_um

__all__ = [
    "kaplan_meier_mean_nearest_neighbour_um",
    "kaplan_meier_survival_curve_um",
    "local_count_border_verdicts",
]


def _checked_distance(value_um: float, name: str) -> float:
    if value_um < 0.0:
        raise ValueError(
            f"{name} must be a non-negative distance in micrometres, got "
            f"{float_text(value_um)}"
        )
    return value_um


def _float_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype != np.float64:
        raise TypeError(f"{name} must be a float64 numpy.ndarray with shape (N,)")
    return array


# ----------------------------------------------------------------------------
# Fixed-radius local count
# ----------------------------------------------------------------------------


def local_count_border_verdicts(
    nucleus_ids, counts, centroid_boundary_distance_um, radius_um: float
) -> list[dict]:
    """Pair each nucleus's neighbour count with its frame distance and decide completeness.

    Parameters
    ----------
    nucleus_ids
        1-D int64 array of unique nucleus labels.
    counts
        1-D int64 array of non-negative local counts, parallel to
        ``nucleus_ids``.
    centroid_boundary_distance_um
        1-D float64 array of finite, non-negative centroid-to-frame
        distances in micrometres, parallel to ``nucleus_ids``.
    radius_um : float
        Counting radius in micrometres, finite and non-negative.

    Returns
    -------
    list of dict
        One dict per nucleus, ordered by ascending label, with ``label``,
        ``count``, ``centroid_boundary_distance_um`` and ``border_eligible``.
        Ineligible nuclei keep their count: the value is a real observation
        of a truncated disc, and reporting it alongside the verdict lets a
        consumer see how much of a field was ineligible instead of inferring
        it from a gap.

    Raises
    ------
    TypeError
        If an array has the wrong dtype or is not 1-D.
    ValueError
        On mismatched lengths, a negative count, a negative or non-finite
        distance or radius, or a repeated label.

    Notes
    -----
    A nucleus is eligible when ``boundary_distance >= radius``. The
    comparison is non-strict because at exactly ``radius`` the counting disc
    is tangent to the frame from the inside and still contains no unobserved
    area, so the count is whole. ``spatstat.explore``'s border-corrected
    ``K`` is strict here and drops that nucleus (module Notes). Eligibility
    is decided on position alone, so restricting an average to the eligible
    nuclei does not select on the count being averaged.
    """
    ids = np.asarray(nucleus_ids)
    observed = np.asarray(counts)
    if ids.ndim != 1 or ids.dtype != np.int64:
        raise TypeError("nucleus_ids must be an int64 numpy.ndarray with shape (N,)")
    if observed.ndim != 1 or observed.dtype != np.int64:
        raise TypeError("counts must be an int64 numpy.ndarray with shape (N,)")
    boundaries = _float_vector(centroid_boundary_distance_um, "centroid_boundary_distance_um")
    if not (ids.shape[0] == observed.shape[0] == boundaries.shape[0]):
        raise ValueError(
            f"nucleus_ids length {ids.shape[0]} must match counts length {observed.shape[0]} "
            f"and centroid_boundary_distance_um length {boundaries.shape[0]}"
        )
    count_pairs = []
    distance_pairs = []
    for label, count, boundary in zip(ids.tolist(), observed.tolist(), boundaries.tolist()):
        if count < 0:
            raise ValueError(
                f"local nucleus count must be non-negative, got {count} for label {label}"
            )
        count_pairs.append((label, count))
        distance_pairs.append((label, validate_finite_um(boundary, "centroid_boundary_distance_um")))
    radius_um = validate_finite_um(radius_um, "radius_um")

    if not (radius_um >= 0.0):
        raise ValueError(
            f"local nucleus count radius must be non-negative, got {float_text(radius_um)}"
        )
    distances: dict[int, float] = {}
    for label, distance in distance_pairs:
        _checked_distance(distance, "nucleus centroid boundary distance")
        if label in distances:
            raise ValueError(
                f"nucleus label {label} appears more than once in the boundary distances"
            )
        distances[label] = distance
    seen_counts: dict[int, int] = {}
    for label, count in count_pairs:
        if label in seen_counts:
            raise ValueError(
                f"nucleus label {label} appears more than once in the counts"
            )
        seen_counts[label] = count
    missing_from_distances = sorted(label for label in seen_counts if label not in distances)
    missing_from_counts = sorted(label for label in distances if label not in seen_counts)
    if missing_from_distances or missing_from_counts:
        raise ValueError(
            "nucleus labels disagree between the counts and the boundary distances: "
            f"absent from the boundary distances {missing_from_distances}, "
            f"absent from the counts {missing_from_counts}"
        )
    return [
        {
            "label": label,
            "count": seen_counts[label],
            "centroid_boundary_distance_um": distances[label],
            "border_eligible": distances[label] >= radius_um,
        }
        for label in sorted(seen_counts)
    ]


# ----------------------------------------------------------------------------
# Edge-corrected mean nearest-neighbour distance
# ----------------------------------------------------------------------------


class _ProductLimitCurve(NamedTuple):
    """The product-limit survival curve over one field's censored observations.

    ``steps`` holds each distinct complete distance in ascending order paired
    with the survival value in force *after* the drop at that distance.
    Between two consecutive steps the curve is constant, and before the first
    it is one, so these pairs determine the whole curve. The restricted mean
    and the pointwise survival are both read off the same steps, so the two
    views can never describe different curves.
    """

    steps: list[tuple[float, float]]
    uncensored_count: int
    censored_count: int


def _censored_observations(nearest_neighbour_um, centroid_boundary_distance_um):
    """Reduce each nucleus's neighbour and frame distances to ``(observed_um, complete)``.

    The observation is the smaller of the two, applying the reference
    implementation's ``pmin``; it is complete (uncensored) when the nearest
    visible neighbour is no further than the frame, the reference's
    non-strict ``nnd <= bdry``. When the neighbour is closer than the frame,
    no unobserved nucleus can be nearer, so the distance is the true one;
    otherwise all that is known is that the true distance exceeds the
    distance to the frame.
    """
    neighbours = _float_vector(nearest_neighbour_um, "nearest_neighbour_um")
    boundaries = _float_vector(centroid_boundary_distance_um, "centroid_boundary_distance_um")
    if neighbours.shape[0] != boundaries.shape[0]:
        raise ValueError(
            f"nearest_neighbour_um length {neighbours.shape[0]} must match "
            f"centroid_boundary_distance_um length {boundaries.shape[0]}"
        )
    observations = []
    for neighbour, boundary in zip(neighbours.tolist(), boundaries.tolist()):
        neighbour = validate_finite_um(neighbour, "nearest_neighbour_um")
        boundary = validate_finite_um(boundary, "centroid_boundary_distance_um")
        _checked_distance(neighbour, "nearest-neighbour distance")
        _checked_distance(boundary, "nucleus centroid boundary distance")
        uncensored = neighbour <= boundary
        observations.append((neighbour if uncensored else boundary, uncensored))
    return observations


def _product_limit_curve(observations) -> _ProductLimitCurve | None:
    """Build the product-limit curve over ``(observed_um, complete)`` pairs.

    At each distinct complete distance ``t`` with ``e`` completions among the
    ``n`` nuclei still at risk (those whose observation is at least ``t``),
    the curve is scaled by ``1 - e/n``. A complete and a censored observation
    at the same distance are both at risk there. ``None`` when no observation
    is complete, since the curve then has no step at all.
    """
    if not observations:
        return None
    for value, _ in observations:
        _checked_distance(value, "censored neighbour observation")
    ordered = sorted(observations, key=lambda observation: observation[0])
    uncensored_count = sum(1 for _, complete in ordered if complete)
    censored_count = len(ordered) - uncensored_count
    if uncensored_count == 0:
        return None
    total = len(ordered)
    survival = 1.0
    steps = []
    index = 0
    while index < total:
        time = ordered[index][0]
        end = index
        while end < total and ordered[end][0] == time:
            end += 1
        events = sum(1 for _, complete in ordered[index:end] if complete)
        if events > 0:
            at_risk = total - index
            survival *= 1.0 - float(events) / float(at_risk)
            steps.append((time, survival))
        index = end
    return _ProductLimitCurve(steps, uncensored_count, censored_count)


def kaplan_meier_mean_nearest_neighbour_um(
    nearest_neighbour_um, centroid_boundary_distance_um
) -> dict | None:
    """Kaplan-Meier estimate of a field's mean nearest-neighbour nucleus distance.

    Corrects for neighbours outside the imaged frame: censors each nucleus's
    pair of distances, builds the product-limit survival curve and
    integrates it.

    Parameters
    ----------
    nearest_neighbour_um
        1-D float64 array of each nucleus's nearest visible neighbour
        distance in micrometres, finite and non-negative.
    centroid_boundary_distance_um
        1-D float64 array of each nucleus's centroid-to-frame distance in
        micrometres, parallel to ``nearest_neighbour_um``.

    Returns
    -------
    dict or None
        ``None`` when no observation is complete (the curve has no step and
        the mean is not estimable); otherwise ``mean_um``,
        ``restricted_to_um`` (where the integral stopped),
        ``uncensored_count`` and ``censored_count``.

    Raises
    ------
    TypeError
        If an array is not 1-D float64.
    ValueError
        On mismatched lengths, a negative or non-finite distance, or a
        non-finite mean.

    Notes
    -----
    Each pair is reduced to the observation ``min(neighbour, frame)``,
    complete (uncensored) when ``neighbour <= frame``: a neighbour closer
    than the frame leaves no room for a nearer unobserved nucleus, so its
    distance is the true one; otherwise the true distance is only known to
    exceed the frame distance. At each distinct complete distance ``t`` with
    ``e`` completions among the ``n`` nuclei still at risk (those whose
    observation is at least ``t``), the curve is scaled by ``1 - e/n``; a
    complete and a censored observation at the same distance are both at
    risk there.

    The mean is the area under the survival curve, which for a step function
    is the sum of each step's height times its width. The integral stops at
    the largest complete observation: past it the curve is flat at a
    positive value and every remaining nucleus is censored, so the area out
    to infinity is not identified by the data, and carrying the curve to
    zero there would invent a tail.
    """
    curve = _product_limit_curve(
        _censored_observations(nearest_neighbour_um, centroid_boundary_distance_um)
    )
    if curve is None:
        return None
    previous_time = 0.0
    previous_survival = 1.0
    area = 0.0
    for time, survival_after in curve.steps:
        # The step ending at `time` is held at the survival in force before the drop there.
        area += previous_survival * (time - previous_time)
        previous_time = time
        previous_survival = survival_after
    if not math.isfinite(area):
        raise ValueError(
            "Kaplan-Meier mean nearest-neighbour distance produced a non-finite value"
        )
    return {
        "mean_um": area,
        "restricted_to_um": previous_time,
        "uncensored_count": curve.uncensored_count,
        "censored_count": curve.censored_count,
    }


def kaplan_meier_survival_curve_um(
    nearest_neighbour_um, centroid_boundary_distance_um, query_um
) -> list[float] | None:
    """The survival curve :func:`kaplan_meier_mean_nearest_neighbour_um` integrates.

    It is exposed so the estimator can be compared point by point against an
    independent implementation (``spatstat.explore::Gest``) rather than only
    through its integral.

    Parameters
    ----------
    nearest_neighbour_um, centroid_boundary_distance_um
        As :func:`kaplan_meier_mean_nearest_neighbour_um`.
    query_um
        1-D float64 array of distances in micrometres, each finite and
        non-negative.

    Returns
    -------
    list of float or None
        The curve at each query distance ``r``: the estimated probability
        that a nucleus's nearest neighbour lies **further** than ``r``, one
        minus the nearest-neighbour distance distribution at ``r``. ``None``
        when no observation is complete, matching the mean.

    Raises
    ------
    TypeError, ValueError
        As :func:`kaplan_meier_mean_nearest_neighbour_um`, and for a
        negative or non-finite query.

    Notes
    -----
    The curve is right-continuous: a drop at exactly ``r`` is already taken,
    which makes the value the complement of a distribution function
    evaluated at the same point. Beyond the largest complete observation the
    curve stays at the flat positive value it reaches there; it is the mean,
    not the curve, that must stop at that horizon.
    """
    observations = _censored_observations(nearest_neighbour_um, centroid_boundary_distance_um)
    queries = [
        validate_finite_um(value, "query_um")
        for value in _float_vector(query_um, "query_um").tolist()
    ]
    curve = _product_limit_curve(observations)
    if curve is None:
        return None
    survivals = []
    for query in queries:
        distance = _checked_distance(query, "survival curve query distance")
        survival = 1.0
        for time, survival_after in curve.steps:
            if time <= distance:
                survival = survival_after
            else:
                break
        survivals.append(survival)
    return survivals
