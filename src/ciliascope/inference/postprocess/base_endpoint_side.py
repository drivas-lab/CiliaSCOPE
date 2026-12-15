"""Which end of a cilium a trained base head calls the base.

A base head trained with the endpoint-side target (``endpoint_side_v1``) is
asked a binary question per cilium, not where the basal body is: of the two
ends of the cilium's centreline, which is the base? Decoding asks the same
question of the head's output: trace the centreline, score the head's output
around each of its two endpoints, and take the higher one.
:func:`endpoint_side_base_points` decodes on whatever grid the instances and
scores share; :func:`base_points_on_model_grid` is the decode an nnU-Net
runner applies.

Notes
-----
The training target marks, for each cilium with base evidence (a persistent
basal-body point, whether a person placed it or a recipe predicted it, or a
parent link's base coordinate), the centreline endpoint nearer that evidence,
and the head learns to score that endpoint above the other.

The decoding rule is exactly the one the held-out validation panel scores
(:func:`ciliascope.benchmarking.metrics.cilium_instance_metrics.base_endpoint_side_accuracy`):

* the two endpoints are the ends of the skeletonize-traced centreline of the
  cilium's centre-line mask, its mask with the interior holes filled that the
  optics cannot resolve at the grid's pixel size
  (:func:`~ciliascope.measurement.estimators.centerline.centerline_mask`, then
  :func:`~ciliascope.measurement.estimators.centerline.trace_skeletonize_centerline_mask`
  and :func:`~ciliascope.measurement.estimators.centerline.endpoint_pixels_from_path`),
  the same pair the training target was built on;
* a cilium whose centreline cannot be traced, or whose two ends land on one
  pixel, has no base side and gets no point, as it gets no target in training;
* each endpoint's score is the masked local mean of :func:`pooled_endpoint_score`
  (radius :data:`DEFAULT_ENDPOINT_POOL_RADIUS` by default; radius 0 is the
  single endpoint pixel);
* the endpoint with the larger score is the base, and a tie goes to the
  endpoint that comes first in row-major order, which is what ``argmax`` over
  ``np.nonzero`` order does in the panel;
* a cilium either of whose endpoint scores is not finite (NaN or infinite,
  for instance a float16 overflow in the head) gets no point: no comparison
  with a non-finite score decides which end is the base, and ``argmax`` would
  otherwise return the first end in row-major order as if the head had
  chosen it. The run warns how many cilia were left without a base this way.

With pool radius 0 the score can be logits or probabilities: only the
comparison between the two endpoints matters, and the sigmoid is monotone.
With pooling the two are not interchangeable: the mean of the probabilities
and the mean of the logits over two neighbourhoods can rank them differently,
because the sigmoid is not linear.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy import ndimage

from ciliascope.data.model_grid_geometry import ModelCaseGeometry
from ciliascope.measurement.estimators.centerline import (
    CenterlineExtractionError,
    centerline_mask,
    endpoint_pixels_from_path,
    trace_skeletonize_centerline_mask,
)

Pixel = tuple[int, int]

#: Default half-width (in pixels) of the masked local neighborhood averaged
#: around each centerline endpoint when reading the base head (radius 1 = 3x3
#: window restricted to the cilium mask and strictly closer to that endpoint
#: than to the opposite endpoint).
DEFAULT_ENDPOINT_POOL_RADIUS: int = 1


def pooled_endpoint_score(
    base_scores: np.ndarray,
    cilium_mask: np.ndarray,
    endpoint: Pixel,
    other_endpoint: Pixel,
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> float:
    """Masked local mean of ``base_scores`` around ``endpoint`` inside ``cilium_mask``.

    Averages pixels within the ``(2 * pool_radius + 1)`` square centred at
    ``endpoint`` (clipped to the image) that belong to ``cilium_mask`` and
    are strictly closer (in squared pixel distance) to ``endpoint`` than to
    ``other_endpoint``, so the two endpoint neighbourhoods are always
    disjoint even on short cilia. The endpoint pixel itself is always
    included, so the support is never empty.

    Parameters
    ----------
    base_scores : np.ndarray
        2-D base-head output; averaged in float64.
    cilium_mask : np.ndarray
        2-D mask of the cilium, same shape as ``base_scores``.
    endpoint, other_endpoint : Pixel
        ``(row, col)`` of the endpoint being scored and of the opposite one.
    pool_radius : int
        Half-width in pixels of the square window; 0 returns the single
        pixel score at ``endpoint``.

    Returns
    -------
    float
        The masked mean score.

    Raises
    ------
    ValueError
        If ``pool_radius`` is negative.
    """
    radius = int(pool_radius)
    if radius < 0:
        raise ValueError(f"pool_radius must be non-negative, got {pool_radius!r}")
    r0, c0 = int(endpoint[0]), int(endpoint[1])
    if radius == 0:
        return float(base_scores[r0, c0])
    r1, c1 = int(other_endpoint[0]), int(other_endpoint[1])
    height, width = base_scores.shape
    row_lo = max(0, r0 - radius)
    row_hi = min(height, r0 + radius + 1)
    col_lo = max(0, c0 - radius)
    col_hi = min(width, c0 + radius + 1)
    rows = np.arange(row_lo, row_hi)[:, None]
    cols = np.arange(col_lo, col_hi)[None, :]
    d_self = (rows - r0) ** 2 + (cols - c0) ** 2
    d_other = (rows - r1) ** 2 + (cols - c1) ** 2
    mask = np.asarray(cilium_mask[row_lo:row_hi, col_lo:col_hi], dtype=bool) & (d_self < d_other)
    # Always include the endpoint pixel itself so support is never empty.
    mask[r0 - row_lo, c0 - col_lo] = True
    window = np.asarray(base_scores[row_lo:row_hi, col_lo:col_hi], dtype=np.float64)
    return float(window[mask].mean())


def pooled_endpoint_pair_scores(
    base_scores: np.ndarray,
    cilium_mask: np.ndarray,
    endpoints: tuple[Pixel, Pixel],
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> tuple[float, float]:
    """Masked local mean base-head scores for an ordered pair of endpoints.

    Each endpoint is scored by :func:`pooled_endpoint_score` with the other
    as ``other_endpoint``; the returned pair follows ``endpoints`` order.
    """
    first, second = endpoints
    return (
        pooled_endpoint_score(base_scores, cilium_mask, first, second, pool_radius=pool_radius),
        pooled_endpoint_score(base_scores, cilium_mask, second, first, pool_radius=pool_radius),
    )


def cilium_centreline_endpoints(
    cilium_mask: np.ndarray, *, pixel_size_um: float
) -> tuple[Pixel, Pixel] | None:
    """The two centreline endpoint pixels of one cilium mask, in row-major order.

    Parameters
    ----------
    cilium_mask : np.ndarray
        Mask of one cilium.
    pixel_size_um : float
        Pixel size of the mask in micrometres; it sets which interior holes
        the centre line is traced across.

    Returns
    -------
    tuple[Pixel, Pixel] | None
        The endpoints, the row-major smaller first; ``None`` when the
        centreline cannot be traced or both ends fall on one pixel, since
        such a cilium has no base side to decide.
    """

    centerline = centerline_mask(cilium_mask, pixel_size_um=pixel_size_um)
    try:
        path = trace_skeletonize_centerline_mask(centerline)
    except CenterlineExtractionError:
        return None
    endpoints = endpoint_pixels_from_path(path, centerline)
    if endpoints is None:
        return None
    first, last = endpoints
    if first == last:
        return None
    return (first, last) if first <= last else (last, first)


def choose_base_endpoint(
    base_scores: np.ndarray,
    endpoints: tuple[Pixel, Pixel],
    *,
    cilium_mask: np.ndarray | None = None,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> Pixel:
    """The endpoint the head scores higher; a tie goes to the first in row-major order.

    Parameters
    ----------
    base_scores : np.ndarray
        2-D base-head output.
    endpoints : tuple[Pixel, Pixel]
        The two centreline endpoints, in any order.
    cilium_mask : np.ndarray | None
        Mask of the cilium. When given and ``pool_radius > 0`` the
        endpoints are compared by :func:`pooled_endpoint_pair_scores`;
        otherwise by the single pixel score at each endpoint.
    pool_radius : int
        Pooling half-width in pixels.

    Returns
    -------
    Pixel
        The chosen base endpoint.

    Raises
    ------
    ValueError
        If either endpoint's score is not finite; no end can be chosen on it.
    """

    ordered, scores = _row_major_endpoint_scores(
        base_scores, endpoints, cilium_mask=cilium_mask, pool_radius=pool_radius
    )
    if not all(math.isfinite(score) for score in scores):
        raise ValueError(
            f"base scores {scores!r} at the ends {ordered!r} are not finite; "
            "no end can be chosen on them"
        )
    return ordered[int(np.argmax(scores))]


def _row_major_endpoint_scores(
    base_scores: np.ndarray,
    endpoints: tuple[Pixel, Pixel],
    *,
    cilium_mask: np.ndarray | None,
    pool_radius: int,
) -> tuple[list[Pixel], list[float]]:
    """The two endpoints in row-major order and the score each is compared on."""

    ordered = sorted(endpoints)
    if cilium_mask is not None and pool_radius > 0:
        scores = list(
            pooled_endpoint_pair_scores(
                base_scores, cilium_mask, (ordered[0], ordered[1]), pool_radius=pool_radius
            )
        )
    else:
        scores = [float(base_scores[pixel]) for pixel in ordered]
    return ordered, scores


def endpoint_side_base_points(
    cilium_instances: np.ndarray,
    base_scores: np.ndarray,
    *,
    pixel_size_um: float,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> dict[int, Pixel]:
    """Each cilium's base endpoint, keyed by its instance label.

    Each cilium is decided on a crop of its bounding box widened by
    ``max(1, pool_radius)`` pixels, so the mask has background on every
    side and the pooling window fits.

    Parameters
    ----------
    cilium_instances : np.ndarray
        2-D label image, 0 is background.
    base_scores : np.ndarray
        The base head's output on the same grid.
    pixel_size_um : float
        Pixel size of that grid in micrometres.
    pool_radius : int
        Pooling half-width in pixels, see :func:`choose_base_endpoint`.

    Returns
    -------
    dict[int, Pixel]
        Integer ``(row, col)`` pixels of the shared grid. A label with no
        traceable centreline, or with a non-finite score at either end, is
        absent from the result, never filled; for the latter a
        ``UserWarning`` says how many cilia were left without a base and why.

    Raises
    ------
    ValueError
        If ``cilium_instances`` is not 2-D or ``base_scores`` has a
        different shape.
    """

    instances = np.asarray(cilium_instances)
    scores = np.asarray(base_scores)
    if instances.ndim != 2:
        raise ValueError(f"cilium_instances must be 2-D, got shape {instances.shape}")
    if scores.shape != instances.shape:
        raise ValueError(
            f"base_scores shape {scores.shape} does not match cilium_instances "
            f"shape {instances.shape}"
        )
    points: dict[int, Pixel] = {}
    if not np.any(instances):
        return points
    labels = instances.astype(np.int64, copy=False)
    margin = max(1, int(pool_radius))
    cilium_count = 0
    non_finite_count = 0
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        cilium_count += 1
        # At least one pixel of background (and enough room for pooling) on every side.
        rows = slice(max(box[0].start - margin, 0), min(box[0].stop + margin, labels.shape[0]))
        cols = slice(max(box[1].start - margin, 0), min(box[1].stop + margin, labels.shape[1]))
        local_mask = labels[rows, cols] == index
        endpoints = cilium_centreline_endpoints(
            local_mask, pixel_size_um=pixel_size_um
        )
        if endpoints is None:
            continue
        ordered, pair_scores = _row_major_endpoint_scores(
            scores[rows, cols], endpoints, cilium_mask=local_mask, pool_radius=pool_radius
        )
        if not all(math.isfinite(score) for score in pair_scores):
            non_finite_count += 1
            continue
        chosen_local = ordered[int(np.argmax(pair_scores))]
        points[index] = (chosen_local[0] + rows.start, chosen_local[1] + cols.start)
    if non_finite_count:
        warnings.warn(
            f"{non_finite_count} of {cilium_count} cilia were left with no predicted "
            "base: the base head's scores at their ends were not finite (NaN or "
            "infinite), so neither end could be chosen.",
            stacklevel=2,
        )
    return points


def base_points_on_model_grid(
    cilium_instances_native: np.ndarray,
    base_scores_grid: np.ndarray,
    geometry: ModelCaseGeometry,
) -> dict[int, tuple[float, float]]:
    """Each native cilium's base point, decided on the model's grid.

    The native cilium labels are moved onto the preprocessed grid the head's
    output lives on (the same move the validation panel applied to its
    reference labels), decided there by :func:`endpoint_side_base_points`
    with centre lines traced at the grid's pixel size, and each chosen grid
    pixel is carried back to native pixel coordinates.

    Parameters
    ----------
    cilium_instances_native : np.ndarray
        The run's cilium label image at native resolution.
    base_scores_grid : np.ndarray
        The base head's ``(Y', X')`` output for the same case.
    geometry : ModelCaseGeometry
        The case's native-to-grid geometry, which also supplies the grid's
        pixel size.

    Returns
    -------
    dict[int, tuple[float, float]]
        Native ``(row, col)`` base points keyed by native label; the labels
        keep their ids through the resample. A cilium that vanishes on the
        grid (smaller than a grid pixel) or whose centreline cannot be
        traced there gets no point.
    """

    native = np.asarray(cilium_instances_native)
    on_grid = geometry.labels_to_grid(native)
    chosen = endpoint_side_base_points(
        on_grid, base_scores_grid, pixel_size_um=geometry.pixel_size_um
    )
    return {
        int(cilium_id): geometry.grid_pixel_to_native(
            *pixel, native_spatial_shape=native.shape
        )
        for cilium_id, pixel in chosen.items()
    }


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class BaseEnsembleDecision:
    """Shift-invariant ensemble base-side decision across one or more models.

    Attributes
    ----------
    chosen_end : str
        ``"a"`` or ``"b"``.
    mean_logit_margin : float
        ``mean(logit_a - logit_b)`` over models; the decision statistic.
    mean_pairwise_prob_a : float
        ``mean(sigmoid(logit_a - logit_b))`` over models; diagnostic.
    per_model_margins : tuple[float, ...]
        ``logit_a - logit_b`` per model, in input order.

    Notes
    -----
    Because endpoint-side cross-entropy depends only on ``logit_a - logit_b``,
    each model's base head has an arbitrary per-model additive gauge constant.
    Averaging ``sigmoid(logit_a) - sigmoid(logit_b)`` is sensitive to that gauge;
    averaging the pairwise margin ``mean(logit_a - logit_b)`` (primary) and the
    pairwise probability ``mean(sigmoid(logit_a - logit_b))`` (diagnostic) are
    both strictly invariant to adding arbitrary per-model constants.
    """

    chosen_end: str
    mean_logit_margin: float
    mean_pairwise_prob_a: float
    per_model_margins: tuple[float, ...]


def ensemble_base_endpoint_logits(
    per_model_logit_pairs: Sequence[tuple[float, float]],
) -> BaseEnsembleDecision:
    """Combine ``(logit_a, logit_b)`` pairs across models via shift-invariant margins.

    Choose ``"a"`` when ``mean(logit_a - logit_b) >= 0`` (matching the
    row-major tie break when endpoint ``a`` precedes ``b``), else ``"b"``.
    The sigmoid of each margin is computed in a form that does not overflow
    for large margins. Why margins rather than per-end probabilities are
    averaged: :class:`BaseEnsembleDecision`.

    Parameters
    ----------
    per_model_logit_pairs : Sequence[tuple[float, float]]
        One ``(logit_a, logit_b)`` pair per model.

    Returns
    -------
    BaseEnsembleDecision
        The chosen end, the mean margin, the mean pairwise probability of
        ``a`` and the per-model margins.

    Raises
    ------
    ValueError
        If no pair is given, or a pair's difference is not finite.
    """
    if not per_model_logit_pairs:
        raise ValueError("ensemble_base_endpoint_logits requires at least one model")
    margins: list[float] = []
    pairwise_probs: list[float] = []
    for logit_a, logit_b in per_model_logit_pairs:
        delta = float(logit_a) - float(logit_b)
        if not math.isfinite(delta):
            raise ValueError(f"non-finite base logit pair ({logit_a!r}, {logit_b!r})")
        margins.append(delta)
        pairwise_probs.append(_stable_sigmoid(delta))
    mean_margin = float(sum(margins) / len(margins))
    mean_prob_a = float(sum(pairwise_probs) / len(pairwise_probs))
    return BaseEnsembleDecision(
        chosen_end="a" if mean_margin >= 0.0 else "b",
        mean_logit_margin=mean_margin,
        mean_pairwise_prob_a=mean_prob_a,
        per_model_margins=tuple(margins),
    )


def ensemble_base_logit_planes(base_planes: Sequence[np.ndarray]) -> np.ndarray:
    """Combine dense ``(H, W)`` base logit planes across models shift-invariantly.

    Centres each model's plane by its spatial mean in float64 before
    averaging, so that for any pair of points (or pooled endpoint
    neighbourhoods) ``a, b``, ``E(a) - E(b) == mean_m(B_m(a) - B_m(b))``
    without the cancellation error that large arbitrary additive logit
    offsets between models would otherwise cause. A plane holding a
    non-finite value (a float16 overflow, say) is centred by the mean of its
    finite values, so the combined plane is non-finite only at those pixels
    and the cilia elsewhere are decided as without them; a plane with no
    finite value leaves the whole combined plane non-finite. A plane of
    finite values is centred by its plain ``np.mean``.

    Parameters
    ----------
    base_planes : Sequence[np.ndarray]
        One 2-D logit plane per model, all the same shape.

    Returns
    -------
    np.ndarray
        The mean of the centred planes, C-contiguous float32.

    Raises
    ------
    ValueError
        If no plane is given, the first plane is not 2-D, or the shapes
        differ.
    """
    if not base_planes:
        raise ValueError("ensemble_base_logit_planes requires at least one plane")
    first = np.asarray(base_planes[0], dtype=np.float64)
    if first.ndim != 2:
        raise ValueError(f"base_planes entries must be 2-D, got shape {first.shape}")
    accum = np.zeros(first.shape, dtype=np.float64)
    for plane in base_planes:
        arr = np.asarray(plane, dtype=np.float64)
        if arr.shape != first.shape:
            raise ValueError(
                f"base_planes shapes must match; got {arr.shape} vs {first.shape}"
            )
        finite = np.isfinite(arr)
        if finite.all():
            centre = float(np.mean(arr))
        elif finite.any():
            centre = float(np.mean(arr[finite]))
        else:
            centre = math.nan
        accum += arr - centre
    return np.ascontiguousarray(accum / float(len(base_planes)), dtype=np.float32)


def base_points_as_float(points: Mapping[int, Pixel]) -> dict[int, tuple[float, float]]:
    """The points as ``(row, col)`` floats, the form a base coordinate is stored in."""

    return {int(key): (float(value[0]), float(value[1])) for key, value in points.items()}


__all__ = [
    "BaseEnsembleDecision",
    "DEFAULT_ENDPOINT_POOL_RADIUS",
    "base_points_as_float",
    "base_points_on_model_grid",
    "choose_base_endpoint",
    "cilium_centreline_endpoints",
    "endpoint_side_base_points",
    "ensemble_base_endpoint_logits",
    "ensemble_base_logit_planes",
    "pooled_endpoint_pair_scores",
    "pooled_endpoint_score",
]
