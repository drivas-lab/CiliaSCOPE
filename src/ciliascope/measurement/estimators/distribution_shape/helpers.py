"""Helpers shared across distribution-shape tiers.

Each function operates on a 1-D intensity profile sampled along a
cilium centerline. Helpers that return absolute physical quantities
name their coordinate argument ``arclength_um`` and require
micrometres. Unit-normalized helpers accept any consistent arclength
unit because the scale cancels from the returned dimensionless ratio.

Every helper has an analytical ground-truth test, as the numerics
estimators of :mod:`ciliascope.numerics` do.

The per-metric functions here (``ks_distance_from_uniform``,
``intensity_weighted_skewness`` and the rest) are the named Python-level oracle
surface: each evaluates one key of ``compute_intensity_profile_descriptors``
so the analytical tests and the source-replication parity checks (for
example ``intensity_weighted_skewness`` against SciPy) can address a single
quantity by name. The measurement tiers do not call them; they call the
descriptor function once per cilium and read every key from its result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ciliascope.numerics.intensity.background import INNER_SEPARATION_TOLERANCE_UM
from ciliascope.numerics.intensity.profile_stats import compute_intensity_profile_descriptors

__all__ = [
    "DistributionShapeAnnulusParameters",
    "parse_annulus_parameters",
]


def straight_index_path(n: int) -> np.ndarray:
    """(N, 2) straight path with unit spacing, for profile-only descriptor calls.

    The profile descriptors take a path alongside the profile; a
    descriptor that depends only on sample order is evaluated on this
    index-spaced straight line.
    """
    return np.column_stack([np.zeros(n, dtype=np.float64), np.arange(n, dtype=np.float64)])


def _path_from_arclength(arclength: np.ndarray) -> np.ndarray:
    """(N, 2) path whose cumulative chord length is *arclength* less its start.

    The descriptors measure arclength from the first path point, so a path
    reproduces only a non-decreasing arclength, and reproduces it relative to
    ``arclength[0]``. A decreasing arclength is refused; a caller whose
    quantity depends on the origin adds ``arclength[0]`` back.
    """
    arclength = np.asarray(arclength, dtype=np.float64)
    if arclength.ndim != 1 or arclength.size == 0:
        raise ValueError(f"arclength must be a non-empty 1-D array, got shape {arclength.shape}")
    if np.any(np.diff(arclength) < 0.0):
        raise ValueError("arclength must be non-decreasing")
    return np.column_stack(
        [np.zeros(len(arclength), dtype=np.float64), arclength - arclength[0]]
    )


def ks_distance_from_uniform(profile: np.ndarray) -> float | None:
    """Kolmogorov-Smirnov distance of a profile's intensity from uniform.

    Parameters
    ----------
    profile : np.ndarray
        Non-empty 1-D intensity profile.

    Returns
    -------
    float or None
        Dimensionless distance in ``[0, 1]``, 0 for a uniform profile;
        ``None`` when the total intensity is zero, because the empirical
        distribution is undefined.

    Raises
    ------
    ValueError
        If ``profile`` is not 1-D or is empty.

    Notes
    -----
    The profile is a discrete distribution over its sample positions: the
    empirical CDF at sample ``i`` is the cumulative intensity through ``i``
    divided by the total intensity, and the uniform CDF at the same position
    is ``(i + 1) / N``. The KS distance is the supremum of
    ``|F_emp - F_unif|`` over the sample positions.
    """

    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1-D, got shape {profile.shape}")
    if profile.size == 0:
        raise ValueError("profile must be non-empty")

    d = compute_intensity_profile_descriptors(
        profile, straight_index_path(profile.size), 1.0, None, None,
    )
    return d["ks_distance_from_uniform"]


def intensity_roughness_pair(profile: np.ndarray) -> tuple[float | None, float | None]:
    """Pair of roughness measures over a 1-D intensity profile.

    Parameters
    ----------
    profile : np.ndarray
        1-D intensity profile with at least 2 samples.

    Returns
    -------
    tuple of (float or None, float or None)
        ``(mean_first_difference, shot_noise_companion)``, with
        ``mean_first_difference = mean(|diff(profile)|) / mean(profile)``,
        the direct first-difference norm, and
        ``shot_noise_companion = std(diff(profile)) / mean(profile)``, the
        matching std-of-differences ratio. ``(None, None)`` when the profile
        mean is zero, because the ratios are undefined.

    Raises
    ------
    ValueError
        If ``profile`` is not 1-D or has fewer than 2 samples.

    Notes
    -----
    For a Poisson profile with mean ``<I>`` the shot-noise companion has the
    analytical target value ``sqrt(2 / <I>)``; comparing the observed
    companion to that target judges whether the observed roughness is
    consistent with the shot-noise floor.
    """

    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1-D, got shape {profile.shape}")
    if profile.size < 2:
        raise ValueError(
            f"profile must have at least 2 samples for first differences, got {profile.size}"
        )

    d = compute_intensity_profile_descriptors(
        profile, straight_index_path(profile.size), 1.0, None, None,
    )
    return (d["roughness_first_difference"], d["roughness_shot_noise"])


def length_fraction_above_background(
    profile: np.ndarray,
    background: float,
    arclength: np.ndarray,
) -> float:
    """Fraction of centerline arclength strictly above ``background``.

    Parameters
    ----------
    profile : np.ndarray
        Finite 1-D intensity profile with at least two samples.
    background : float
        Finite threshold, in the profile's intensity units.
    arclength : np.ndarray
        Finite, non-decreasing arclength of each sample, spanning a positive
        length; any consistent unit.

    Returns
    -------
    float
        Dimensionless fraction in ``[0, 1]``.

    Raises
    ------
    ValueError
        On a shape mismatch, too few samples, a non-finite value, a
        decreasing arclength or a zero total length.

    Notes
    -----
    The profile is piecewise-linear over the arclength coordinates. Segment
    portions whose interpolated value is strictly greater than
    ``background`` contribute their length; equality at the threshold
    contributes only zero-length boundary points.
    """

    profile = np.asarray(profile, dtype=np.float64)
    arclength = np.asarray(arclength, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1-D, got shape {profile.shape}")
    if arclength.ndim != 1:
        raise ValueError(f"arclength must be 1-D, got shape {arclength.shape}")
    if profile.shape != arclength.shape:
        raise ValueError(
            f"profile shape {profile.shape} must equal arclength shape {arclength.shape}"
        )
    if profile.size < 2:
        raise ValueError("profile must contain at least two samples")
    if not np.all(np.isfinite(profile)):
        raise ValueError("profile must contain only finite values")
    if not np.all(np.isfinite(arclength)):
        raise ValueError("arclength must contain only finite values")
    if not math.isfinite(background):
        raise ValueError(f"background must be finite, got {background}")

    spans = np.diff(arclength)
    if np.any(spans < 0.0):
        raise ValueError("arclength must be monotonically nondecreasing")
    total_length = float(arclength[-1] - arclength[0])
    if total_length <= 0.0:
        raise ValueError("arclength must span a positive total length")

    d = compute_intensity_profile_descriptors(
        profile, _path_from_arclength(arclength), 1.0, background, None,
    )
    return d["length_fraction_above_background"]


def spatial_spread_normalized(
    profile: np.ndarray,
    arclength: np.ndarray,
) -> float | None:
    """Intensity-weighted spread along normalized arclength.

    Parameters
    ----------
    profile : np.ndarray
        Finite, non-empty, background-subtracted 1-D intensity profile
        sampled along the centerline.
    arclength : np.ndarray
        Finite, non-decreasing arclength of each sample, physical or in
        pixels.

    Returns
    -------
    float or None
        ``sigma_s / L`` for the piecewise-linear intensity profile on that
        support, so a flat profile over any sampled path has the continuous
        value ``1 / (2 * sqrt(3))``; ``None`` when no positive residual
        signal remains.

    Raises
    ------
    ValueError
        On a shape mismatch, an empty profile, a non-finite value or a
        decreasing arclength.

    Notes
    -----
    Negative residuals after background subtraction are clipped to zero
    because they cannot define probability mass.
    """

    profile = np.asarray(profile, dtype=np.float64)
    arclength = np.asarray(arclength, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(f"profile must be 1-D, got shape {profile.shape}")
    if arclength.ndim != 1:
        raise ValueError(f"arclength must be 1-D, got shape {arclength.shape}")
    if profile.shape != arclength.shape:
        raise ValueError(
            f"profile shape {profile.shape} must equal arclength shape {arclength.shape}"
        )
    if profile.size == 0:
        raise ValueError("profile must be non-empty")
    if not np.all(np.isfinite(profile)):
        raise ValueError("profile must contain only finite values")
    if not np.all(np.isfinite(arclength)):
        raise ValueError("arclength must contain only finite values")

    if profile.size > 1:
        spans = np.diff(arclength)
        if np.any(spans < 0.0):
            raise ValueError("arclength must be monotonically nondecreasing")

    d = compute_intensity_profile_descriptors(
        profile, _path_from_arclength(arclength), 1.0, 0.0, None,
    )
    return d["spatial_spread_normalized"]


def first_moment_um_from_base(profile: np.ndarray, arclength_um: np.ndarray) -> float | None:
    """Intensity-weighted centroid of arclength from the base, in um.

    Parameters
    ----------
    profile : np.ndarray
        Non-empty 1-D intensity profile ``I``.
    arclength_um : np.ndarray
        Non-decreasing arclength ``s`` of each sample in micrometres; the
        measurement run base-anchors it so ``s_0 = 0``.

    Returns
    -------
    float or None
        ``sum(I_i * s_i) / sum(I_i)`` in micrometres; ``None`` when the total
        intensity is zero, so the centroid is undefined.

    Raises
    ------
    ValueError
        If the arrays are not 1-D, differ in shape, are empty, or the
        arclength decreases.
    """

    profile = np.asarray(profile, dtype=np.float64)
    arclength_um = np.asarray(arclength_um, dtype=np.float64)
    if profile.ndim != 1 or arclength_um.ndim != 1:
        raise ValueError(
            f"profile and arclength_um must be 1-D, got shapes "
            f"{profile.shape} and {arclength_um.shape}"
        )
    if profile.shape != arclength_um.shape:
        raise ValueError(
            f"profile shape {profile.shape} must equal arclength_um shape {arclength_um.shape}"
        )
    if profile.size == 0:
        raise ValueError("profile must be non-empty")

    d = compute_intensity_profile_descriptors(
        profile, _path_from_arclength(arclength_um), 1.0, None, None,
    )
    moment = d["first_moment_um_from_base"]
    return None if moment is None else moment + float(arclength_um[0])


def intensity_weighted_skewness(
    profile: np.ndarray, arclength_um: np.ndarray
) -> tuple[float, float] | None:
    """Skewness of the intensity-weighted arclength distribution.

    Parameters
    ----------
    profile : np.ndarray
        1-D intensity profile ``p``.
    arclength_um : np.ndarray
        Non-decreasing arclength ``s`` of each sample in micrometres, same
        shape as ``profile``.

    Returns
    -------
    tuple of (float, float) or None
        ``(magnitude, signed)``, where ``signed`` is the Fisher-Pearson
        moment coefficient ``g_1 = m_3 / m_2^(3/2)`` of the distribution
        that weights each ``s_i`` by ``w_i = p_i / sum(p)``, ``m_k`` being
        the weighted central moments ``sum(w_i (s_i - mu)^k)`` about the
        weighted mean ``mu``, and ``magnitude == abs(signed)``. ``None``
        when the total intensity is zero or the weighted variance is not
        positive (a point mass, including any one-sample profile), where
        skewness is undefined.

    Raises
    ------
    ValueError
        If the shapes differ or the arclength decreases.

    Notes
    -----
    No small-sample correction in ``n`` is applied: the samples are a
    deterministic arclength grid, not independent draws, so ``n`` measures
    how finely the centerline was resampled and a correction in it would
    tie the value to the sampling density instead of the intensity
    distribution. With uniform weights the value equals the population
    moment coefficient of the arclength values (``scipy.stats.skew`` with
    ``bias=True``).

    The signed value carries the direction of skewness (positive when
    the heavy tail extends toward larger arclength, negative when
    toward zero), but its sign depends on which end of the path is
    treated as the origin: in nucleus-anchored contexts the apical-
    pole-derived base may sit on the wrong side of the intensity
    centroid, flipping the sign without changing the magnitude.
    Magnitude is therefore the reference-point-invariant quantity;
    nucleus-anchored callers prefer it, basal-body-anchored callers
    take the signed value.
    """

    profile = np.asarray(profile, dtype=np.float64)
    arclength_um = np.asarray(arclength_um, dtype=np.float64)
    if profile.shape != arclength_um.shape:
        raise ValueError(
            f"profile shape {profile.shape} must equal arclength_um shape {arclength_um.shape}"
        )

    d = compute_intensity_profile_descriptors(
        profile, _path_from_arclength(arclength_um), 1.0, None, None,
    )
    mag = d["skewness_magnitude"]
    if mag is None:
        return None
    return (mag, d["skewness_signed"])


@dataclass(frozen=True)
class DistributionShapeAnnulusParameters:
    """Parsed annulus-sampling parameters shared across distribution_shape tiers.

    Attributes
    ----------
    inner_radius_um : float
        Inner edge of the local-background annulus, in micrometres; equals
        ``separation_band_um``.
    outer_radius_um : float
        Outer edge of the annulus, in micrometres; at least
        ``inner_radius_um``.
    separation_band_um : float
        Band dropped between the cilium boundary and the annulus, in
        micrometres.
    min_pixels_for_valid_background : int
        Positive, profile-scoped count of annulus pixels below which the
        annulus median is not estimable.

    Notes
    -----
    The three radii are the geometry passed to
    :func:`ciliascope.measurement.estimators.distribution_shape.annulus.sample_local_background_for_label`.
    """

    inner_radius_um: float
    outer_radius_um: float
    separation_band_um: float
    min_pixels_for_valid_background: int


def parse_annulus_parameters(parameters: dict) -> DistributionShapeAnnulusParameters:
    """Parse and validate the distribution_shape parameter block every tier shares.

    Parameters
    ----------
    parameters : dict
        The tier's declared parameters: ``inner_radius_um``,
        ``outer_radius_um``, ``separation_band_um`` and
        ``min_pixels_for_valid_background``.

    Returns
    -------
    DistributionShapeAnnulusParameters
        The parsed values.

    Raises
    ------
    TypeError
        If ``min_pixels_for_valid_background`` is not an int.
    ValueError
        If a radius is negative or non-finite, the pixel floor is not
        positive, ``inner_radius_um`` and ``separation_band_um`` differ by
        more than the sampler's tolerance, or ``outer_radius_um`` is below
        ``inner_radius_um``.
    """

    inner_radius_um = float(parameters["inner_radius_um"])
    outer_radius_um = float(parameters["outer_radius_um"])
    separation_band_um = float(parameters["separation_band_um"])
    min_pixels_for_valid_background = _parse_positive_int(
        parameters["min_pixels_for_valid_background"],
        field_name="min_pixels_for_valid_background",
    )
    _validate_annulus_radius("inner_radius_um", inner_radius_um)
    _validate_annulus_radius("outer_radius_um", outer_radius_um)
    _validate_annulus_radius("separation_band_um", separation_band_um)
    if abs(inner_radius_um - separation_band_um) > INNER_SEPARATION_TOLERANCE_UM:
        raise ValueError(
            "inner_radius_um must equal separation_band_um for the current "
            "background-annulus sampler; got "
            f"{inner_radius_um} and {separation_band_um}"
        )
    if outer_radius_um < inner_radius_um:
        raise ValueError(
            "outer_radius_um must be >= inner_radius_um; got "
            f"{outer_radius_um} and {inner_radius_um}"
        )

    return DistributionShapeAnnulusParameters(
        inner_radius_um=inner_radius_um,
        outer_radius_um=outer_radius_um,
        separation_band_um=separation_band_um,
        min_pixels_for_valid_background=min_pixels_for_valid_background,
    )


def _validate_annulus_radius(field_name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    if value < 0.0:
        raise ValueError(f"{field_name} must be non-negative, got {value}")


def _parse_positive_int(value: object, *, field_name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{field_name} must be positive, got {parsed}")
    return parsed
