"""Named per-quantity wrappers over the width and intensity profile summaries.

Each function validates one profile and returns one key of
``compute_width_summary``, ``compute_intensity_profile_descriptors`` or
``compute_base_to_tip_intensity_scalars``. They
are the named Python-level oracle surface that the analytical tests and the
source-replication parity checks address one quantity at a time. The
measurement pipeline does not call them; it calls the summary functions once per
cilium and reads every key from the returned mapping.
"""

from __future__ import annotations

import numpy as np

from ciliascope.measurement.estimators.distribution_shape.helpers import straight_index_path
from ciliascope.numerics.geometry.path import cumulative_chord_length
from ciliascope.numerics.intensity.base_to_tip import compute_base_to_tip_intensity_scalars
from ciliascope.numerics.intensity.profile_stats import compute_intensity_profile_descriptors
from ciliascope.numerics.width import compute_width_summary


def _validated_profile(profile_au: np.ndarray) -> np.ndarray:
    profile = np.asarray(profile_au, dtype=np.float64)
    if profile.ndim != 1:
        raise ValueError(
            f"profile must be a 1-D array, got shape {profile.shape}"
        )
    if profile.size == 0:
        raise ValueError("profile must be non-empty")
    if not np.all(np.isfinite(profile)):
        raise ValueError("profile must contain only finite values")
    return profile


def _validated_path(
    path: np.ndarray,
    *,
    expected_samples: int,
    sample_name: str = "profile",
) -> np.ndarray:
    path_array = np.asarray(path, dtype=np.float64)
    if path_array.ndim != 2 or path_array.shape[1] != 2:
        raise ValueError(f"path must have shape (N, 2), got {path_array.shape}")
    if path_array.shape[0] != expected_samples:
        raise ValueError(
            f"path must contain exactly one point per {sample_name} sample, got "
            f"{path_array.shape[0]} path points and {expected_samples} {sample_name} samples"
        )
    cumulative_s = cumulative_chord_length(path_array)
    if float(cumulative_s[-1]) <= 0.0:
        raise ValueError("path must have positive total arclength")
    return path_array


def mean_width_um(width_profile_um: np.ndarray, path: np.ndarray) -> float:
    profile = _validated_profile(width_profile_um)
    if np.any(profile < 0.0):
        raise ValueError("width_profile_um must be non-negative")
    path_array = _validated_path(path, expected_samples=profile.size, sample_name="width")
    return _width_summary(profile, path_array)["mean"]


def _width_summary(profile: np.ndarray, path: np.ndarray) -> dict[str, float]:
    return compute_width_summary(profile, path)


def min_width_um(width_profile_um: np.ndarray) -> float:
    """Minimum per-point width along the cilium centerline, in micrometres."""
    profile = _validated_profile(width_profile_um)
    if np.any(profile < 0.0):
        raise ValueError("width_profile_um must be non-negative")
    return _width_summary(profile, straight_index_path(profile.size))["min"]


def max_width_um(width_profile_um: np.ndarray) -> float:
    """Maximum per-point width along the cilium centerline, in micrometres."""
    profile = _validated_profile(width_profile_um)
    if np.any(profile < 0.0):
        raise ValueError("width_profile_um must be non-negative")
    return _width_summary(profile, straight_index_path(profile.size))["max"]


def intensity_cv(intensity_profile_au: np.ndarray) -> float | None:
    """Coefficient of variation: sigma / |mu|. None when mean is zero."""
    profile = _validated_profile(intensity_profile_au)
    path = straight_index_path(profile.size)
    d = compute_intensity_profile_descriptors(profile, path, 1.0, None, None)
    return d["cv"]


def intensity_peak_count(intensity_profile_au: np.ndarray) -> int:
    """Count strict interior local maxima in an intensity profile."""
    profile = _validated_profile(intensity_profile_au)
    path = straight_index_path(profile.size)
    d = compute_intensity_profile_descriptors(profile, path, 1.0, None, None)
    return d["peak_count"]


def base_tip_mean_intensities_au(
    intensity_profile_au: np.ndarray,
    path: np.ndarray,
    *,
    endpoint_fraction: float,
) -> tuple[float, float]:
    profile = _validated_profile(intensity_profile_au)
    path_array = _validated_path(path, expected_samples=profile.size)
    if not np.isfinite(endpoint_fraction) or not 0.0 < endpoint_fraction <= 0.5:
        raise ValueError(
            f"endpoint_fraction must lie in (0, 0.5], got {endpoint_fraction!r}"
        )
    d = compute_intensity_profile_descriptors(
        profile, path_array, 1.0, None, endpoint_fraction,
    )
    return d["base_mean_au"], d["tip_mean_au"]


def tip_to_base_ratio(
    intensity_profile_au: np.ndarray,
    path: np.ndarray,
    *,
    endpoint_fraction: float,
    background_au: float,
) -> float | None:
    """Ratio of the tip-window to the base-window mean, each above ``background_au``.

    ``path`` runs base to tip and ``background_au`` is the cilium's local
    background in the profile's detector units. Returns ``None`` when either
    window mean is at or below the background.
    """
    profile = _validated_profile(intensity_profile_au)
    path_array = _validated_path(path, expected_samples=profile.size)
    if not np.isfinite(endpoint_fraction) or not 0.0 < endpoint_fraction <= 0.5:
        raise ValueError(
            f"endpoint_fraction must lie in (0, 0.5], got {endpoint_fraction!r}"
        )
    if background_au is None:
        raise ValueError("background_au is required: the ratio is taken above background")
    return compute_base_to_tip_intensity_scalars(
        profile, path_array, endpoint_fraction, "nucleus", background_au
    )["tip_to_base_ratio"]
