"""Built-in measurement estimators included with ciliascope.

Each builder takes the parameter mapping a measurement profile declares for
one ``(quantity, estimator_id)``, validates the values, and returns the
estimator callable. :func:`register_builtin_estimators` registers every
builder with its output columns and the exact parameter keys it accepts; the
registry enforces those keys before a builder runs, so the builders here
validate values only.

Notes
-----
Most estimators are thin adapters over :mod:`ciliascope.numerics`: the
callable passes NumPy arrays to the numerics function, so each quantity has
one analytically tested implementation. The ``tip_base /
base_point_then_nucleus_proximity`` designator is the exception. Its numerics
are Euclidean-distance comparisons between two endpoints and a point, plus a
lexicographic tie-break, with no unit conversion, smoothing or tolerance, so
it stays in this module.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real

import numpy as np

from ciliascope.contracts.measurement_profile import ALL_QUANTITIES
from ciliascope.measurement.registry import iter_registered, register_estimator
from ciliascope.numerics.centerline.orientation import orientation_deg
from ciliascope.numerics.curvature.bspline import curvature_bspline
from ciliascope.numerics.curvature.circle.sliding_window import curvature_amle_sliding
from ciliascope.numerics.curvature.whittaker.curvature import curvature_whittaker
from ciliascope.numerics.curvature.tangent import tangent_bspline
from ciliascope.numerics.curvature.whittaker.tangent import tangent_whittaker
from ciliascope.numerics.geometry.path import resample_uniform
from ciliascope.numerics.intensity.end_enrichment import validate_end_window_um
from ciliascope.numerics.intensity.profile import intensity_profile_disk_sampled_path
from ciliascope.numerics.intensity.saturation import ChannelClipping
from ciliascope.contracts.signal_scalars import (
    END_ENRICHMENT_RATIO_IDS,
    END_ENRICHMENT_REASON_COLUMN,
    END_ENRICHMENT_REGION_IDS,
)
from ciliascope.contracts.within_mask_scalars import WITHIN_MASK_SCALAR_IDS
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_PARAMETER_KEYS,
    BACKGROUND_SUBTRACTED_SCALAR_IDS,
)
from ciliascope.measurement.local_background_payload import (
    LocalBackgroundEstimate,
    LocalBackgroundGeometry,
    estimate_local_background,
)
from ciliascope.numerics.intensity.within_mask import (
    compute_intensity_within_mask_scalars_with_saturation,
)
from ciliascope.numerics.length.bspline import length_bspline_tip_to_tip
from ciliascope.numerics.length.raw import length_raw_chord
from ciliascope.numerics.length.whittaker import length_whittaker
from ciliascope.numerics.mask.shape_descriptors import (
    compute_shape_area_um2,
    compute_shape_axis_major_length_um,
    compute_shape_axis_minor_length_um,
    compute_shape_eccentricity,
    compute_shape_form_factor,
    compute_shape_perimeter_um,
)
from ciliascope.numerics.width import width_path_edt
from ciliascope.numerics.width.aggregates import width_reporting_windows


def _int_parameter(parameters: dict, key: str, *, minimum: int) -> int:
    value = parameters[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{key} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value}")
    return value


def _amle_circle_builder(parameters: dict) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return the sliding-window AMLE curvature estimator callable.

    Parameters
    ----------
    parameters : dict
        ``window_size`` (int, >= 5): consecutive path points per
        osculating-circle fit. ``noise_sigma_floor_um`` (float, >= 0):
        physical trim floor used by the curvature aggregate reducer.

    Returns
    -------
    Callable[[np.ndarray, float], np.ndarray]
        Takes ``(path, pixel_size_um)``, with ``path`` an ``(N, 2)``
        ``float64`` array in pixel coordinates, and returns an
        ``(N - window_size + 1,)`` array of curvatures in inverse
        micrometres.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is out of range.

    Notes
    -----
    The estimator's Monte Carlo tolerance on rasterized semicircles is
    calibrated for ``R <= 40 px``. Above that radius the windowed sub-arc is
    too flat for the curvature signal to clear the rasterization noise, and
    the Whittaker-Henderson estimator is the appropriate choice. This
    tolerance is local to the estimator; the cohort verification gate
    applies its own gate-wide tolerance table.
    """

    _require_noise_sigma_floor_um(parameters)
    window_size = _int_parameter(parameters, "window_size", minimum=5)

    def estimator(path: np.ndarray, pixel_size_um: float) -> np.ndarray:
        return curvature_amle_sliding(path, pixel_size_um, window_size)

    return estimator


def _bspline_tangent_builder(parameters: dict) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return the cubic B-spline analytic per-point tangent estimator.

    Parameters
    ----------
    parameters : dict
        ``trim_k`` (int, >= 0): points trimmed from each end, matching the
        B-spline curvature estimator so the two profiles align sample by
        sample. ``noise_sigma_floor_um`` (float, >= 0): lower bound on
        derivative magnitude before normalization; segments at or below it
        are rejected rather than turned into arbitrary unit vectors.

    Returns
    -------
    Callable[[np.ndarray, float], np.ndarray]
        Takes ``(path, pixel_size_um)`` (the path needs at least 8 points)
        and returns an ``(N - 2·trim_k, 2)`` array of
        ``(tangent_row, tangent_col)`` unit tangents on the smoothed
        centerline. The unit tangent is dimensionless; ``pixel_size_um``
        converts the spline derivative's magnitude to micrometres for the
        comparison with ``noise_sigma_floor_um``.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is out of range.
    """

    noise_sigma_floor_um = _require_noise_sigma_floor_um(parameters)
    trim_k = _int_parameter(parameters, "trim_k", minimum=0)

    def estimator(path: np.ndarray, pixel_size_um: float) -> np.ndarray:
        return tangent_bspline(path, pixel_size_um, trim_k, noise_sigma_floor_um)

    return estimator


def _whittaker_tangent_builder(parameters: dict) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return the Whittaker-Henderson per-point tangent estimator.

    Parameters
    ----------
    parameters : dict
        ``order`` (int, >= 2): difference-penalty order for the
        Whittaker-Henderson smoother; 3 for cilium centerlines, as for the
        curvature estimator (:func:`_whittaker_curvature_builder` gives the
        reason). ``noise_sigma_floor_um`` (float, >= 0): lower bound on the
        central-difference magnitude before normalization; segments at or
        below it are rejected rather than turned into arbitrary unit
        vectors.

    Returns
    -------
    Callable[[np.ndarray, float], np.ndarray]
        Takes ``(path, pixel_size_um)``, resamples the path to uniform
        arclength spacing as the curvature counterpart does, and returns an
        ``(N - 2, 2)`` array of ``(tangent_row, tangent_col)``. The unit
        tangent is dimensionless; ``pixel_size_um`` only converts each
        central-difference magnitude to micrometres for the noise-floor
        test.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is out of range.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    Schmid 2022 §3.2 (the order-3 penalty).
    """

    noise_sigma_floor_um = _require_noise_sigma_floor_um(parameters)
    order = _int_parameter(parameters, "order", minimum=2)

    def estimator(path: np.ndarray, pixel_size_um: float) -> np.ndarray:
        path_array = np.asarray(path, dtype=np.float64)
        resampled = resample_uniform(path_array, path_array.shape[0])
        return tangent_whittaker(resampled, pixel_size_um, order, noise_sigma_floor_um)

    return estimator


def _whittaker_curvature_builder(parameters: dict) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return the Whittaker-Henderson curvature estimator callable.

    Parameters
    ----------
    parameters : dict
        ``order`` (int, >= 2): difference-penalty order for the
        Whittaker-Henderson smoother; 3 for curvature estimation.
        ``noise_sigma_floor_um`` (float, >= 0): physical trim floor used by
        the curvature aggregate reducer.

    Returns
    -------
    Callable[[np.ndarray, float], np.ndarray]
        Takes ``(path, pixel_size_um)``, with ``path`` an ``(N, 2)``
        ``float64`` array in pixel coordinates, resamples it to uniform
        arclength spacing at the same point count, and returns an
        ``(N - 2,)`` array of signed per-point curvatures in inverse
        micrometres (central differences drop the two endpoints).

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is out of range.

    Notes
    -----
    The order-3 penalty preserves slowly-varying curvature while smoothing
    noise; the Whittaker-Henderson tangent and length estimators use the
    same order for the same reason.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    Schmid 2022 §3.2.
    """

    _require_noise_sigma_floor_um(parameters)
    order = _int_parameter(parameters, "order", minimum=2)

    def estimator(path: np.ndarray, pixel_size_um: float) -> np.ndarray:
        # The estimator refuses non-uniform spacing. Resampling to the
        # same point count keeps the output aligned with the caller's path.
        path_array = np.asarray(path, dtype=np.float64)
        resampled = resample_uniform(path_array, path_array.shape[0])
        return curvature_whittaker(resampled, pixel_size_um, order)

    return estimator


def _bspline_curvature_builder(parameters: dict) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return the cubic B-spline analytic curvature estimator callable.

    Parameters
    ----------
    parameters : dict
        ``trim_k`` (int, >= 0, required, no default): points trimmed from
        each end, because the fit to rasterized input has larger residuals
        near the endpoints. Every packaged measurement profile sets 3, and
        the estimator's accuracy calibration covers 3 and 4; other values
        are accepted without a calibrated accuracy claim.
        ``noise_sigma_floor_um`` (float, >= 0): physical trim floor used by
        the curvature aggregate reducer.

    Returns
    -------
    Callable[[np.ndarray, float], np.ndarray]
        Takes ``(path, pixel_size_um)`` (the path needs at least 8 points)
        and returns an ``(N - 2·trim_k,)`` array of signed per-point
        curvatures in inverse micrometres.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is out of range.
    """

    _require_noise_sigma_floor_um(parameters)
    trim_k = _int_parameter(parameters, "trim_k", minimum=0)

    def estimator(path: np.ndarray, pixel_size_um: float) -> np.ndarray:
        return curvature_bspline(path, pixel_size_um, trim_k)

    return estimator


def _require_noise_sigma_floor_um(parameters: dict) -> float:
    raw = parameters["noise_sigma_floor_um"]
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise TypeError(
            "noise_sigma_floor_um must be a real number, "
            f"got {type(raw).__name__}"
        )
    value = float(raw)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(
            "noise_sigma_floor_um must be a non-negative finite value, "
            f"got {raw!r}"
        )
    return value


def _raw_chord_length_builder(
    parameters: dict,
) -> Callable[[np.ndarray, float], dict[str, float]]:
    """Return the raw rasterized Euclidean chord-sum length estimator callable.

    Parameters
    ----------
    parameters : dict
        Empty; the estimator takes no parameters.

    Returns
    -------
    Callable[[np.ndarray, float], dict[str, float]]
        Takes ``(path, pixel_size_um)`` and returns ``length_um`` (the chord
        sum in micrometres) and ``straightness_dimensionless`` (endpoint
        distance over that arclength), both read directly off the
        unsmoothed path.

    Notes
    -----
    This is the known-biased baseline: on rasterized curves the chord sum
    carries a digital-arc bias. The path-primitive contract pins it on
    semicircle fixtures between a regular-polyline lower edge and a
    local-metric upper edge, and shows that Manhattan, squared-chord and
    endpoint-only formulas fall outside that band. Prefer the smoothed
    estimators for any reported length.
    """

    def estimator(path: np.ndarray, pixel_size_um: float) -> dict[str, float]:
        return length_raw_chord(path, pixel_size_um)

    return estimator


def _whittaker_length_builder(
    parameters: dict,
) -> Callable[[np.ndarray, float], dict[str, float]]:
    """Return the Whittaker-Henderson smoothed-chord length estimator callable.

    Parameters
    ----------
    parameters : dict
        ``order`` (int, >= 2): difference-penalty order for the
        Whittaker-Henderson smoother; 3 for cilia paths, as for the
        curvature estimator (:func:`_whittaker_curvature_builder` gives the
        reason).

    Returns
    -------
    Callable[[np.ndarray, float], dict[str, float]]
        Takes ``(path, pixel_size_um)`` and returns ``length_um`` and
        ``straightness_dimensionless``. It smooths the row and column
        coordinates independently at the CV-selected lambda for the given
        order, sums Euclidean chord lengths on the smoothed path, and
        converts to micrometres.

    Raises
    ------
    TypeError
        If ``order`` is not an int.
    ValueError
        If ``order`` is below 2.

    Notes
    -----
    Straightness divides the distance between the *smoothed* path's
    endpoints by that arclength: smoothing moves the endpoints, so a chord
    taken from the raw path would not be a property of the curve whose
    length is being reported.

    References
    ----------
    cite-id: schmid-2022-whittaker-order
    Schmid 2022 §3.2 (the order-3 penalty).
    """

    order = _int_parameter(parameters, "order", minimum=2)

    def estimator(path: np.ndarray, pixel_size_um: float) -> dict[str, float]:
        return length_whittaker(path, pixel_size_um, order)

    return estimator


def _base_point_then_nucleus_proximity_tip_base_builder(
    parameters: dict,
) -> Callable[..., dict]:
    """Return the base / tip designator: base points first, then nucleus proximity.

    Parameters
    ----------
    parameters : dict
        Empty; the designator takes no parameters.

    Returns
    -------
    Callable[..., dict]
        ``estimator(path, nucleus_centroid=None, accepted_base_point_px=None,
        model_base_point_px=None)``. ``path`` is the ``(N, 2)`` ``float64``
        centerline in pixel coordinates (``(row, col)``), ``N >= 2`` so both
        endpoints exist. ``accepted_base_point_px`` is the cilium's
        basal-body point that a person placed or accepted, a ``(2,)``
        ``float64`` ``(row, col)``, or ``None``. ``model_base_point_px`` is
        the base point a trained base head predicted for the cilium, in the
        same form, or ``None``. ``nucleus_centroid`` is the parent nucleus
        centroid in the same form, or ``None`` when no parent nucleus is
        associated. It returns a ``dict`` with ``base_endpoint`` and
        ``tip_endpoint`` (the two centerline endpoints, each ``(2,)``
        ``float64``) and ``base_source``, the evidence that decided. It
        raises ``TypeError`` or ``ValueError`` on a path or point of the
        wrong type, shape or dtype, a non-finite coordinate, or a path whose
        first and last points coincide.

    Notes
    -----
    The evidence is read in order of how directly it observes the base, and
    the first that strictly discriminates the two endpoints decides:

    1. the accepted point: the endpoint nearer it is the base, because a
       basal body sits at the ciliary base (``base_source`` ``"basal_body"``);
    2. the model's point, read the same way (``"model"``): a trained base
       head's reading of the specimen's image, which no person has reviewed;
    3. nucleus proximity: the endpoint nearer the nucleus centroid is the
       base, the convention that the basal body of a primary cilium docks at
       the apical pole of its nucleus (``"nucleus"``);
    4. otherwise the lexicographically smaller ``(row, col)`` endpoint, a
       deterministic tie-break that is not evidence about the specimen
       (``"fallback_lex"``), so a downstream filter can restrict to rows
       whose base was determined from the specimen.

    A point or centroid exactly equidistant from both endpoints does not
    discriminate them, and the next evidence in the order decides. Distances
    are compared squared, so no square root's rounding can flip a tie.

    Every direction-dependent measurement (tip-to-base intensity ratio,
    orientation, the anchored distribution-shape tiers) reads ``base`` and
    ``tip`` from this output, so a silent base flip would propagate to all
    of them.
    """

    def estimator(
        path: np.ndarray,
        nucleus_centroid: np.ndarray | None = None,
        accepted_base_point_px: np.ndarray | None = None,
        model_base_point_px: np.ndarray | None = None,
    ) -> dict:
        if not isinstance(path, np.ndarray):
            raise TypeError(f"path must be a numpy.ndarray, got {type(path).__name__}")
        if path.ndim != 2 or path.shape[1] != 2:
            raise ValueError(f"path must have shape (N, 2), got {path.shape}")
        if path.shape[0] < 2:
            raise ValueError(
                f"path must have at least 2 points to designate a "
                f"base and a tip, got {path.shape[0]}"
            )
        if path.dtype != np.float64:
            raise TypeError(f"path must have dtype float64, got {path.dtype}")
        if not np.all(np.isfinite(path)):
            raise ValueError(
                "path contains a non-finite coordinate; base / tip "
                "designation is undefined on NaN or Inf"
            )
        if np.array_equal(path[0], path[-1]):
            raise ValueError(
                "path must not be a closed loop with identical first and last endpoints"
            )

        endpoint_first = np.array(path[0], dtype=np.float64, copy=True)
        endpoint_last = np.array(path[-1], dtype=np.float64, copy=True)

        for evidence, name, source in (
            (accepted_base_point_px, "accepted_base_point_px", "basal_body"),
            (model_base_point_px, "model_base_point_px", "model"),
            (nucleus_centroid, "nucleus_centroid", "nucleus"),
        ):
            if evidence is None:
                continue
            point = _checked_point(evidence, name)
            d_first_sq = float(np.sum((endpoint_first - point) ** 2))
            d_last_sq = float(np.sum((endpoint_last - point) ** 2))
            if d_first_sq < d_last_sq:
                return {
                    "base_endpoint": endpoint_first,
                    "tip_endpoint": endpoint_last,
                    "base_source": source,
                }
            if d_last_sq < d_first_sq:
                return {
                    "base_endpoint": endpoint_last,
                    "tip_endpoint": endpoint_first,
                    "base_source": source,
                }
        return _fallback_lex_assignment(endpoint_first, endpoint_last)

    return estimator


def _checked_point(point: object, name: str) -> np.ndarray:
    """A ``(2,)`` finite ``float64`` pixel point, or a refusal naming ``name``."""

    if not isinstance(point, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray or None, got {type(point).__name__}")
    if point.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {point.shape}")
    if point.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64, got {point.dtype}")
    if not np.all(np.isfinite(point)):
        raise ValueError(
            f"{name} contains a non-finite value; base / tip designation is "
            "undefined on NaN or Inf"
        )
    return np.array(point, dtype=np.float64, copy=True)


def _fallback_lex_assignment(
    endpoint_first: np.ndarray,
    endpoint_last: np.ndarray,
) -> dict[str, object]:
    first_key = (float(endpoint_first[0]), float(endpoint_first[1]))
    last_key = (float(endpoint_last[0]), float(endpoint_last[1]))
    if first_key <= last_key:
        base, tip = endpoint_first, endpoint_last
    else:
        base, tip = endpoint_last, endpoint_first
    return {
        "base_endpoint": base,
        "tip_endpoint": tip,
        "base_source": "fallback_lex",
    }


def _base_tip_orientation_builder(
    parameters: dict,
) -> Callable[[np.ndarray, np.ndarray], float | None]:
    """Return the base-to-tip orientation-angle estimator.

    Parameters
    ----------
    parameters : dict
        Empty; the estimator takes no parameters.

    Returns
    -------
    Callable[[np.ndarray, np.ndarray], float | None]
        Takes the base and tip endpoints chosen by the declared ``tip_base``
        estimator and returns the signed display angle in degrees, in
        ``(-180, 180]``, or ``None`` when they coincide.
    """

    def estimator(
        base_endpoint: np.ndarray,
        tip_endpoint: np.ndarray,
    ) -> float | None:
        base = np.asarray(base_endpoint, dtype=np.float64)
        tip = np.asarray(tip_endpoint, dtype=np.float64)
        return orientation_deg(base, tip)

    return estimator


def _bspline_length_builder(
    parameters: dict,
) -> Callable[[np.ndarray, float, np.ndarray], dict[str, float]]:
    """Return the cubic B-spline fine-chord arclength estimator callable.

    Parameters
    ----------
    parameters : dict
        Empty. The smoothing budget follows from the Reinsch-Dierckx
        criterion with quantization noise ``sigma_q = sqrt(1/12) px``,
        giving ``S = m/6``.

    Returns
    -------
    Callable[[np.ndarray, float, np.ndarray], dict[str, float]]
        Takes ``(path, pixel_size_um, centerline_mask)`` and returns
        ``length_um``, ``straightness_dimensionless`` and
        ``tip_to_tip_length_um``. It fits a cubic parametric B-spline and
        integrates ``||gamma'(u)||`` per interior knot span via order-10
        Gauss-Legendre quadrature.

    Notes
    -----
    Straightness divides the distance between the *fitted spline's*
    endpoints by that arclength. The fit is a least-squares approximation
    and does not interpolate its data, so a chord taken from the raw path
    can exceed the spline's own arclength and report a cilium straighter
    than straight.

    ``tip_to_tip_length_um`` is the apparent 2-D length from mask boundary to
    mask boundary: the fitted spline extended at each end along its own end
    tangent until it leaves ``centerline_mask``, the mask the path was traced
    from
    (:func:`ciliascope.numerics.length.bspline.length_bspline_tip_to_tip`).
    It is the length reported as the cilium's: the one summaries of cilium
    length and comparisons between conditions read.

    ``length_um`` is the length of the centre line itself, the skeleton-path
    length, about one mask width shorter. It is reported beside the other
    under its own name, and it is the length the measurement itself divides
    and filters by: the minimum cilium length and the totals per micrometre.
    Nothing is measured along the extension, so every position along the
    cilium (widths, curvature, intensity profiles and their end windows) is
    a position on the centre line.
    """

    def estimator(
        path: np.ndarray, pixel_size_um: float, centerline_mask: np.ndarray
    ) -> dict[str, float]:
        return dict(length_bspline_tip_to_tip(path, pixel_size_um, centerline_mask))

    return estimator


def _edt_path_width_builder(
    parameters: dict,
) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """Return the local-width estimator callable.

    Parameters
    ----------
    parameters : dict
        ``endpoint_fraction`` (float, in ``(0, 0.5]``): fraction of total
        arclength in the base and tip width windows; the mid window spans
        the same fraction either side of the midpoint
        (:func:`ciliascope.numerics.width.aggregates.width_reporting_windows`
        validates it).

    Returns
    -------
    Callable[[np.ndarray, np.ndarray, float], np.ndarray]
        Takes ``(path, mask, pixel_size_um)``, with ``path`` the ``(N, 2)``
        ``(row, col)`` centerline and ``mask`` the centre-line mask it was
        traced from (the cilium mask with the interior holes filled that the
        optics cannot resolve, so a missing pixel beside the path does not
        narrow the width there). It computes a pixel-center Euclidean
        distance transform of that mask, samples it bilinearly at each path
        point, doubles the radius to a full width, and returns one width in
        micrometres per path point.

    Notes
    -----
    The reported ``mean_width_um`` integrates this profile over the path's
    arclength (trapezoid rule, divided by total arclength), so unevenly
    spaced samples do not bias it. The elongation the cilium shape check
    reads (:func:`ciliascope.measurement.estimators.centerline.measured_elongation`)
    is the one consumer that takes an unweighted sample mean instead,
    because its ceiling was derived that way.
    """

    width_reporting_windows(parameters["endpoint_fraction"])

    def estimator(path: np.ndarray, mask: np.ndarray, pixel_size_um: float) -> np.ndarray:
        return width_path_edt(path, mask, pixel_size_um)

    return estimator


def _disk_average_intensity_profile_builder(
    parameters: dict,
) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """Return the disk-averaged intensity-profile estimator callable.

    Parameters
    ----------
    parameters : dict
        ``radius_um`` (float, > 0): radius of the centerline-centred disk
        over which the raw channel is averaged at each path sample.
        ``endpoint_fraction`` (float, in ``(0, 0.5]``): fraction of total
        arclength used by the base/tip intensity summaries.
        ``end_window_um`` (float, > 0): length in micrometres of the base,
        neck and tip windows the end-enrichment ratios are read from.

    Returns
    -------
    Callable[[np.ndarray, np.ndarray, float], np.ndarray]
        Takes ``(path, image, pixel_size_um)``, with ``path`` the
        base-to-tip centerline already resampled at about one-pixel
        arclength spacing (the measurement run orients and resamples it) and
        ``image`` one raw ``(H, W)`` channel. It returns one intensity per
        path sample, each an equal-weight disk average of bilinearly
        interpolated image values.

    Raises
    ------
    TypeError
        If a parameter is not a real number.
    ValueError
        If a parameter is non-finite or out of range.
    """

    radius_um = parameters["radius_um"]
    if not isinstance(radius_um, Real) or isinstance(radius_um, bool):
        raise TypeError(f"radius_um must be a real number, got {type(radius_um).__name__}")
    radius_um = float(radius_um)
    if not np.isfinite(radius_um) or radius_um <= 0.0:
        raise ValueError(f"radius_um must be a positive finite real number, got {radius_um!r}")
    endpoint_fraction = parameters["endpoint_fraction"]
    if not isinstance(endpoint_fraction, Real) or isinstance(endpoint_fraction, bool):
        raise TypeError(
            f"endpoint_fraction must be a real number, got {type(endpoint_fraction).__name__}"
        )
    endpoint_fraction = float(endpoint_fraction)
    if not np.isfinite(endpoint_fraction) or not 0.0 < endpoint_fraction <= 0.5:
        raise ValueError(f"endpoint_fraction must lie in (0, 0.5], got {endpoint_fraction!r}")
    end_window_um = parameters["end_window_um"]
    if not isinstance(end_window_um, Real) or isinstance(end_window_um, bool):
        raise TypeError(
            f"end_window_um must be a real number, got {type(end_window_um).__name__}"
        )
    validate_end_window_um(end_window_um)

    def estimator(path: np.ndarray, image: np.ndarray, pixel_size_um: float) -> np.ndarray:
        return intensity_profile_disk_sampled_path(path, image, pixel_size_um, radius_um)

    return estimator


def _distribution_shape_basal_body_anchored_builder(parameters: dict) -> Callable[..., dict]:
    """Return the basal-body-anchored distribution_shape estimator callable.

    Same parameters as the nucleus-anchored tier. The callable takes the
    cilium's accepted basal-body point as ``basal_body_base_endpoint_px`` and adds
    ``intensity_skewness_signed`` to the nucleus-anchored columns, because
    that base is precise enough for the sign of the skewness to mean
    something.
    """
    from ciliascope.measurement.estimators.distribution_shape.basal_body_anchored import (
        build_basal_body_anchored_estimator,
    )

    return build_basal_body_anchored_estimator(parameters)


def _distribution_shape_nucleus_anchored_builder(parameters: dict) -> Callable[..., dict]:
    """Return the nucleus-anchored distribution_shape estimator callable.

    Same parameters as the generic tier. The callable takes the per-cilium
    runtime inputs as keyword arguments,
    including ``nucleus_base_endpoint_px``, the base endpoint the tip/base
    designation chose (whichever evidence decided it), and returns
    the generic-tier columns plus three base-anchored moments
    (``intensity_first_moment_um_from_base``,
    ``intensity_centroid_offset_from_midpoint_um``,
    ``intensity_skewness_magnitude``). Only the skewness magnitude is
    reported, because it does not depend on which end is the base.
    """
    from ciliascope.measurement.estimators.distribution_shape.nucleus_anchored import (
        build_nucleus_anchored_estimator,
    )

    return build_nucleus_anchored_estimator(parameters)


def _distribution_shape_generic_builder(parameters: dict) -> Callable[..., dict]:
    """Return the generic-tier distribution_shape estimator callable.

    Parameters
    ----------
    parameters : dict
        ``inner_radius_um`` (float): inner edge of the per-cilium
        local-background annulus. ``outer_radius_um`` (float): outer edge of
        the annulus. ``separation_band_um`` (float): dropped band between
        the cilium boundary and the annulus, clearing the
        diffraction-limited PSF skirt; must equal ``inner_radius_um``.
        ``min_pixels_for_valid_background`` (int): fewest annulus pixels for
        which the background median counts as estimable.

    Returns
    -------
    Callable[..., dict]
        Takes the per-cilium runtime inputs as keyword arguments
        (``profile``, ``path_px``, ``pixel_size_um``, ``image_au``,
        ``cilium_label_mask``, ``current_label``, ``nucleus_mask``) and
        returns the generic-tier scalar columns.
    """
    from ciliascope.measurement.estimators.distribution_shape.generic import build_generic_estimator

    return build_generic_estimator(parameters)


def _distribution_shape_generic_minimal_builder(parameters: dict) -> Callable[..., dict]:
    """Return the local-background-only distribution_shape callable.

    Same parameters as the generic tier. The callable emits only the
    local-background columns and needs no intensity profile, so a profile
    can measure distribution shape without declaring an aperture radius.
    """
    from ciliascope.measurement.estimators.distribution_shape.generic import (
        build_generic_minimal_estimator,
    )

    return build_generic_minimal_estimator(parameters)


def _not_measured_builder(parameters: dict) -> Callable[..., object]:
    def estimator(*_args, **_kwargs):
        raise RuntimeError("not_measured does not produce runtime output")

    return estimator


def _centerline_medial_axis_builder(
    parameters: dict,
) -> Callable[[int, np.ndarray], np.ndarray]:
    """Return the medial-axis centerline path-producer callable.

    No parameters. The callable takes ``(cilium_id, centerline_mask)``, the
    :data:`ciliascope.measurement.path_provider.PathProvider` signature
    (the cilium mask with its unresolved interior holes already filled),
    and returns the ``(N, 2)`` ``(row, col)`` polyline from
    :func:`ciliascope.measurement.estimators.centerline.trace_medial_axis_centerline_mask`.

    The callable traces only; it does not apply the cilium shape check
    (``centerline.admit_filament``), so it returns a path for a round
    blob that a measurement run refuses. To apply the same admission
    criteria as a measurement run, use
    ``path_provider.build_path_provider_from_profile``, which traces
    the centerline and checks the shape of the object.
    """

    def estimator(_: int, centerline_mask: np.ndarray) -> np.ndarray:
        from ciliascope.measurement.estimators.centerline import (
            trace_medial_axis_centerline_mask,
        )

        return trace_medial_axis_centerline_mask(centerline_mask)

    return estimator


def _centerline_skeletonize_builder(
    parameters: dict,
) -> Callable[[int, np.ndarray], np.ndarray]:
    """Return the skeletonize centerline path-producer callable.

    No parameters. The callable returns the polyline from
    :func:`ciliascope.measurement.estimators.centerline.trace_skeletonize_centerline_mask`; it is
    used the same way as the medial-axis builder and likewise traces
    without the admission check.
    """

    def estimator(_: int, centerline_mask: np.ndarray) -> np.ndarray:
        from ciliascope.measurement.estimators.centerline import (
            trace_skeletonize_centerline_mask,
        )

        return trace_skeletonize_centerline_mask(centerline_mask)

    return estimator


def _mask_shape_builder(
    column: str,
    primitive: Callable[..., float],
    *,
    uses_pixel_size: bool,
) -> Callable[[dict], Callable[[np.ndarray, float], dict[str, float]]]:
    """Return a no-parameter builder for one mask-shape scalar.

    The callable takes ``(mask, pixel_size_um)`` and returns
    ``{column: value}``; eccentricity is dimensionless and ignores the
    pixel size. ``primitive`` is one of the shape descriptors in
    ``ciliascope.numerics.mask.shape_descriptors``.
    """

    def builder(parameters: dict) -> Callable[[np.ndarray, float], dict[str, float]]:
        def estimator(mask: np.ndarray, pixel_size_um: float) -> dict[str, float]:
            mask_array = np.asarray(mask, dtype=bool)
            if uses_pixel_size:
                value = primitive(mask_array, pixel_size_um)
            else:
                value = primitive(mask_array)
            return {column: float(value)}

        return estimator

    return builder


def _intensity_within_mask_builder(
    parameters: dict,
) -> Callable[[np.ndarray, np.ndarray, ChannelClipping | None], dict[str, float | None]]:
    """Return the within-mask intensity reduction callable.

    No parameters. The callable takes ``(image, mask, channel_clipping)``:
    one raw channel, the boolean cilium mask of the same shape, and whether
    the channel clipped in its field (``None`` when that could not be
    judged). It returns the seven magnitude reductions over the foreground
    intensities (minimum, maximum, mean, median, population standard
    deviation, integrated sum, and the mean of the brightest tenth) with the
    clip value and the fraction of the foreground sitting at it: no value
    and zero for a channel that did not clip, both ``None`` for one that
    could not be judged.

    Neither a centerline nor a pixel size takes part. The reductions are
    over an unordered set of detector values, so they remain available for
    a cilium whose centerline derivation fails, and none of them carries a
    spatial dimension.

    The brightest-tenth value is the exact empirical upper-decile tail
    mean rather than the average of a rounded voxel count, so it is
    continuous in the foreground size and defined for masks of every size.
    """

    def estimator(
        image: np.ndarray,
        mask: np.ndarray,
        channel_clipping: ChannelClipping | None = None,
    ) -> dict[str, float | None]:
        return dict(
            compute_intensity_within_mask_scalars_with_saturation(
                image,
                np.asarray(mask, dtype=bool),
                channel_clipping,
            )
        )

    return estimator


def _local_ring_median_builder(
    parameters: dict,
) -> Callable[..., LocalBackgroundEstimate]:
    """Return the local-background estimator for the segmentation channel.

    Parameters
    ----------
    parameters : dict
        All lengths in micrometres
        (:mod:`ciliascope.numerics.intensity.local_background` defines each).
        ``growth_um`` (float, >= 0): how far the cilium's mask is grown to
        collect the light the optics spread beyond it. ``ring_gap_um``
        (float, >= 0): the gap between the grown region and the background
        ring. ``ring_width_um`` (float, > 0): the ring's radial width.
        ``bin_um`` (float, > 0): the width of the bins the grown region is
        summed in along the centerline, base to tip.

    Returns
    -------
    Callable[..., LocalBackgroundEstimate]
        Takes ``(image, cilium_label_mask, current_label, pixel_size_um,
        channel_clipping)`` and returns a
        :class:`~ciliascope.measurement.local_background_payload.LocalBackgroundEstimate`:
        the channel's background statistics and background-subtracted
        intensities, read as a mapping of the declared columns, with the
        grown region and ring they were taken over. The total per micrometre
        of length and the binned profile need the cilium's length and
        centerline and are added where those are measured.
    """

    geometry = LocalBackgroundGeometry.from_parameters(parameters)

    def estimator(
        image: np.ndarray,
        cilium_label_mask: np.ndarray,
        current_label: int,
        pixel_size_um: float,
        channel_clipping: ChannelClipping | None = None,
    ) -> LocalBackgroundEstimate:
        regions = geometry.regions(cilium_label_mask, current_label, pixel_size_um)
        return estimate_local_background(geometry, regions, image, channel_clipping)

    return estimator


_INTENSITY_WITHIN_MASK_SCALAR_COLUMNS = WITHIN_MASK_SCALAR_IDS
_LENGTH_SCALAR_COLUMNS = ("length_um", "straightness_dimensionless")
# The B-spline estimator alone also reports the tip-to-tip length, because its
# fitted curve has an analytic tangent at each end to extend along. The raw
# chord sum's curve is the pixel path, whose last step points in one of eight
# directions, and the Whittaker-Henderson tangent is a central difference that
# is undefined at the two end samples; extending along either one's final
# chord reads a straight capsule several pixels long at most orientations.
_BSPLINE_LENGTH_SCALAR_COLUMNS = (*_LENGTH_SCALAR_COLUMNS, "tip_to_tip_length_um")
_CURVATURE_SCALAR_COLUMNS = (
    "curvature_interior_median_per_um",
    # The arclength of the interior the median is taken over, so a reader
    # can hold short interiors, whose median is least reliable, to a
    # stricter floor than the one the measurement applies.
    "curvature_interior_arclength_um",
    "curvature_interior_iqr_per_um",
    "curvature_robust_max_per_um",
    "curvature_p99_per_um",
    "curvature_sign_changes",
    "curvature_signed_mean_per_um",
    "total_turning_rad",
    "bending_energy_per_um",
    "curvature_interior_refused_reason",
)
_CURVATURE_PROFILE_COLUMNS = ("curvature_per_um",)
_WIDTH_SCALAR_COLUMNS = (
    "mean_width_um",
    "max_width_um",
    "min_width_um",
    "width_at_base_um",
    "width_at_tip_um",
    "width_mid_um",
    "width_taper_ratio",
    "width_local_min_um",
    "width_constriction_count",
    "width_local_max_um",
    "width_bulge_count",
)
_WIDTH_PROFILE_COLUMNS = ("width_along_arclength",)
_WIDTH_PARAMETER_KEYS = ("endpoint_fraction",)
_AMLE_CURVATURE_PARAMETER_KEYS = ("window_size", "noise_sigma_floor_um")
_WHITTAKER_PARAMETER_KEYS = ("order",)
_WHITTAKER_CURVATURE_PARAMETER_KEYS = ("order", "noise_sigma_floor_um")
_BSPLINE_CURVATURE_PARAMETER_KEYS = ("trim_k", "noise_sigma_floor_um")
_TANGENT_PROFILE_COLUMNS = ("tangent_row", "tangent_col")
_BSPLINE_TANGENT_PARAMETER_KEYS = ("trim_k", "noise_sigma_floor_um")
_WHITTAKER_TANGENT_PARAMETER_KEYS = ("order", "noise_sigma_floor_um")
_DISK_AVERAGE_PARAMETER_KEYS = ("radius_um", "endpoint_fraction", "end_window_um")
_DISTRIBUTION_SHAPE_GENERIC_PARAMETER_KEYS = (
    "inner_radius_um",
    "outer_radius_um",
    "separation_band_um",
    "min_pixels_for_valid_background",
)
_DISTRIBUTION_SHAPE_ANCHORED_PARAMETER_KEYS = _DISTRIBUTION_SHAPE_GENERIC_PARAMETER_KEYS
_DISTRIBUTION_SHAPE_GENERIC_MINIMAL_PARAMETER_KEYS = _DISTRIBUTION_SHAPE_GENERIC_PARAMETER_KEYS
_INTENSITY_PROFILE_SCALAR_COLUMNS = (
    "base_intensity_au",
    "tip_intensity_au",
    "tip_to_base_ratio",
    "intensity_end_disparity_ratio",
    # The base window, the shaft, the neck window and the tip window of the
    # background-subtracted profile, each ``end_window_um`` long but the
    # shaft, the three ratios between them, and why a cilium has none.
    *END_ENRICHMENT_REGION_IDS,
    *END_ENRICHMENT_RATIO_IDS,
    END_ENRICHMENT_REASON_COLUMN,
    "mean_intensity_on_centerline_au",
    # The trapezoid-rule line integral of the intensity along the
    # centerline, in detector units times micrometres. Because it carries
    # micrometres it depends on the pixel-size calibration, which is why
    # the column name says so and why comparing it across datasets
    # requires their calibrations to be right.
    "integrated_intensity_on_centerline_au_um",
    "intensity_cv",
    "n_peaks",
)
_INTENSITY_PROFILE_PROFILE_COLUMNS = ("intensity_au",)
_TIP_BASE_SCALAR_COLUMNS = (
    "base_row_px",
    "base_col_px",
    "tip_row_px",
    "tip_col_px",
    "base_designation_source",
)
_ORIENTATION_SCALAR_COLUMNS = ("orientation_deg",)
_DISTRIBUTION_SHAPE_GENERIC_SCALAR_COLUMNS = (
    "intensity_cv",
    "intensity_spatial_spread",
    "ks_distance_from_uniform",
    "intensity_roughness_first_difference",
    "intensity_roughness_shot_noise_companion",
    "length_fraction_above_background",
    "intensity_over_background_mean",
    "intensity_over_background_max",
    "local_background_median_au",
    "local_background_n_pixels_sampled",
    "local_background_status",
    "local_background_inner_radius_um",
    "local_background_outer_radius_um",
    "local_background_separation_band_um",
)
_DISTRIBUTION_SHAPE_GENERIC_MINIMAL_SCALAR_COLUMNS = (
    "local_background_median_au",
    "local_background_n_pixels_sampled",
    "local_background_status",
    "local_background_inner_radius_um",
    "local_background_outer_radius_um",
    "local_background_separation_band_um",
)
_DISTRIBUTION_SHAPE_NUCLEUS_SCALAR_COLUMNS = (
    *_DISTRIBUTION_SHAPE_GENERIC_SCALAR_COLUMNS,
    "intensity_first_moment_um_from_base",
    "intensity_centroid_offset_from_midpoint_um",
    "intensity_skewness_magnitude",
)
_DISTRIBUTION_SHAPE_BASAL_BODY_SCALAR_COLUMNS = (
    *_DISTRIBUTION_SHAPE_NUCLEUS_SCALAR_COLUMNS,
    "intensity_skewness_signed",
)
# (quantity, shape descriptor, whether it takes the pixel size). Each is
# registered as "<quantity>_regionprops" with one scalar column named after
# the quantity.
_MASK_SHAPE_SCALARS = (
    ("area_um2", compute_shape_area_um2, True),
    ("perimeter_um", compute_shape_perimeter_um, True),
    ("form_factor", compute_shape_form_factor, True),
    ("eccentricity", compute_shape_eccentricity, False),
    ("axis_major_length_um", compute_shape_axis_major_length_um, True),
    ("axis_minor_length_um", compute_shape_axis_minor_length_um, True),
)

_BUILTIN_ESTIMATOR_BUILDERS: tuple[
    tuple[
        str,
        str,
        Callable[..., object],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
    ],
    ...,
] = (
    *(
        (
            quantity,
            "not_measured",
            _not_measured_builder,
            (),
            (),
            (),
        )
        for quantity in ALL_QUANTITIES
    ),
    # A measurement run maps these ids to trace functions itself, in
    # `path_provider.build_path_provider_from_profile`; a new or renamed
    # skeleton_path id has to be added there too.
    ("skeleton_path", "medial_axis", _centerline_medial_axis_builder, (), (), ()),
    ("skeleton_path", "skeletonize", _centerline_skeletonize_builder, (), (), ()),
    (
        "distribution_shape",
        "generic_minimal",
        _distribution_shape_generic_minimal_builder,
        _DISTRIBUTION_SHAPE_GENERIC_MINIMAL_SCALAR_COLUMNS,
        (),
        _DISTRIBUTION_SHAPE_GENERIC_MINIMAL_PARAMETER_KEYS,
    ),
    (
        "curvature",
        "amle_circle",
        _amle_circle_builder,
        _CURVATURE_SCALAR_COLUMNS,
        _CURVATURE_PROFILE_COLUMNS,
        _AMLE_CURVATURE_PARAMETER_KEYS,
    ),
    (
        "curvature",
        "whittaker",
        _whittaker_curvature_builder,
        _CURVATURE_SCALAR_COLUMNS,
        _CURVATURE_PROFILE_COLUMNS,
        _WHITTAKER_CURVATURE_PARAMETER_KEYS,
    ),
    (
        "curvature",
        "bspline",
        _bspline_curvature_builder,
        _CURVATURE_SCALAR_COLUMNS,
        _CURVATURE_PROFILE_COLUMNS,
        _BSPLINE_CURVATURE_PARAMETER_KEYS,
    ),
    (
        "tangent",
        "bspline",
        _bspline_tangent_builder,
        (),
        _TANGENT_PROFILE_COLUMNS,
        _BSPLINE_TANGENT_PARAMETER_KEYS,
    ),
    (
        "tangent",
        "whittaker",
        _whittaker_tangent_builder,
        (),
        _TANGENT_PROFILE_COLUMNS,
        _WHITTAKER_TANGENT_PARAMETER_KEYS,
    ),
    ("length", "raw_chord", _raw_chord_length_builder, _LENGTH_SCALAR_COLUMNS, (), ()),
    (
        "length",
        "whittaker",
        _whittaker_length_builder,
        _LENGTH_SCALAR_COLUMNS,
        (),
        _WHITTAKER_PARAMETER_KEYS,
    ),
    (
        "length",
        "bspline",
        _bspline_length_builder,
        _BSPLINE_LENGTH_SCALAR_COLUMNS,
        (),
        (),
    ),
    (
        "width",
        "edt_path",
        _edt_path_width_builder,
        _WIDTH_SCALAR_COLUMNS,
        _WIDTH_PROFILE_COLUMNS,
        _WIDTH_PARAMETER_KEYS,
    ),
    *(
        (
            quantity,
            f"{quantity}_regionprops",
            _mask_shape_builder(quantity, primitive, uses_pixel_size=uses_pixel_size),
            (quantity,),
            (),
            (),
        )
        for quantity, primitive, uses_pixel_size in _MASK_SHAPE_SCALARS
    ),
    (
        "intensity_within_mask",
        "masked_reduction",
        _intensity_within_mask_builder,
        _INTENSITY_WITHIN_MASK_SCALAR_COLUMNS,
        (),
        (),
    ),
    (
        "background_subtracted_intensity",
        "local_ring_median",
        _local_ring_median_builder,
        BACKGROUND_SUBTRACTED_SCALAR_IDS,
        (),
        BACKGROUND_PARAMETER_KEYS,
    ),
    (
        "intensity_profile",
        "disk_average",
        _disk_average_intensity_profile_builder,
        _INTENSITY_PROFILE_SCALAR_COLUMNS,
        _INTENSITY_PROFILE_PROFILE_COLUMNS,
        _DISK_AVERAGE_PARAMETER_KEYS,
    ),
    (
        "tip_base",
        "base_point_then_nucleus_proximity",
        _base_point_then_nucleus_proximity_tip_base_builder,
        _TIP_BASE_SCALAR_COLUMNS,
        (),
        (),
    ),
    (
        "orientation",
        "base_tip",
        _base_tip_orientation_builder,
        _ORIENTATION_SCALAR_COLUMNS,
        (),
        (),
    ),
    (
        "distribution_shape",
        "generic",
        _distribution_shape_generic_builder,
        _DISTRIBUTION_SHAPE_GENERIC_SCALAR_COLUMNS,
        (),
        _DISTRIBUTION_SHAPE_GENERIC_PARAMETER_KEYS,
    ),
    (
        "distribution_shape",
        "nucleus_anchored",
        _distribution_shape_nucleus_anchored_builder,
        _DISTRIBUTION_SHAPE_NUCLEUS_SCALAR_COLUMNS,
        (),
        _DISTRIBUTION_SHAPE_ANCHORED_PARAMETER_KEYS,
    ),
    (
        "distribution_shape",
        "basal_body_anchored",
        _distribution_shape_basal_body_anchored_builder,
        _DISTRIBUTION_SHAPE_BASAL_BODY_SCALAR_COLUMNS,
        (),
        _DISTRIBUTION_SHAPE_ANCHORED_PARAMETER_KEYS,
    ),
)


def register_builtin_estimators() -> None:
    """Register every built-in estimator builder with the estimator registry.

    Each ``(quantity, estimator_id)`` is registered with its builder, scalar
    and profile output columns, and the exact parameter keys it accepts.

    Raises
    ------
    ValueError
        If any built-in pair is already registered
        (:func:`ciliascope.measurement.registry.register_estimator`).

    Notes
    -----
    The registry fails closed on duplicate registration, so this is not
    idempotent: a caller that re-registers must call
    :func:`ciliascope.measurement.registry.clear_registry` first, and
    repeated measurement calls should use
    :func:`ensure_builtin_estimators_registered` instead.
    """

    for (
        quantity,
        estimator_id,
        builder,
        scalar_columns,
        profile_columns,
        parameter_keys,
    ) in _BUILTIN_ESTIMATOR_BUILDERS:
        register_estimator(
            quantity,
            estimator_id,
            builder,
            scalar_columns=scalar_columns,
            profile_columns=profile_columns,
            parameter_keys=parameter_keys,
        )


def ensure_builtin_estimators_registered() -> None:
    """Register the built-ins if none are registered; refuse a partial set.

    Safe to call repeatedly, unlike :func:`register_builtin_estimators`.

    Raises
    ------
    RuntimeError
        If some but not all built-in pairs are registered.
    """

    builtin_keys = {
        (quantity, estimator_id)
        for (
            quantity,
            estimator_id,
            _builder,
            _scalar_columns,
            _profile_columns,
            _parameter_keys,
        ) in _BUILTIN_ESTIMATOR_BUILDERS
    }
    registered = set(iter_registered())
    missing = builtin_keys - registered
    if not missing:
        return
    present = builtin_keys & registered
    if present:
        missing_text = ", ".join(
            f"{quantity}/{estimator_id}" for quantity, estimator_id in sorted(missing)
        )
        present_text = ", ".join(
            f"{quantity}/{estimator_id}" for quantity, estimator_id in sorted(present)
        )
        raise RuntimeError(
            "builtin estimator registry is partially populated; "
            f"present={present_text}; missing={missing_text}"
        )
    register_builtin_estimators()
