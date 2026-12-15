"""Generic-tier distribution_shape estimators and the columns every tier shares.

The generic tier consumes the per-cilium 1-D intensity profile and the
mask context the runtime supplies for every cilium, and emits these scalar
columns:

  intensity_cv
  intensity_spatial_spread
  ks_distance_from_uniform
  intensity_roughness_first_difference
  intensity_roughness_shot_noise_companion
  length_fraction_above_background
  intensity_over_background_mean
  intensity_over_background_max
  local_background_median_au
  local_background_n_pixels_sampled
  local_background_status
  local_background_inner_radius_um
  local_background_outer_radius_um
  local_background_separation_band_um

Background-referenced columns are filled only when the local-background
sampler reports ``status == "ok"`` and are ``None`` otherwise. The radii
and status are always recorded, so a row shows the geometry that was
attempted and why the estimate is missing when it is.

No tier takes an end window: the moments the anchored tiers add are taken
over the whole profile from a known base. The minimal generic tier samples
only the local-background annulus, so a profile can report it without
declaring an intensity profile.

The anchored tiers in this package extend these columns, so the background
sampling and the column mapping from the profile-descriptor result live here
once.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ciliascope.measurement.estimators.distribution_shape.annulus import (
    sample_local_background_for_label,
)
from ciliascope.measurement.estimators.distribution_shape.helpers import (
    DistributionShapeAnnulusParameters,
    parse_annulus_parameters,
)
from ciliascope.numerics.intensity.profile_stats import compute_intensity_profile_descriptors


def build_generic_estimator(parameters: dict) -> Callable[..., dict]:
    """Return the generic-tier callable for one parameter binding.

    Parameters
    ----------
    parameters : dict
        The shared annulus parameters
        (:func:`~ciliascope.measurement.estimators.distribution_shape.helpers.parse_annulus_parameters`),
        validated here so a bad binding fails before any cilium is measured.

    Returns
    -------
    Callable[..., dict]
        Takes the per-cilium inputs as keyword arguments and returns
        the generic-tier columns.
    """

    parsed = parse_annulus_parameters(parameters)

    def estimator(
        *,
        profile: np.ndarray,
        path_px: np.ndarray,
        pixel_size_um: float,
        image_au: np.ndarray,
        cilium_label_mask: np.ndarray | None,
        current_label: int | None,
        nucleus_mask: np.ndarray | None,
    ) -> dict:
        descriptors, background = profile_descriptors(
            parsed,
            profile=np.asarray(profile, dtype=np.float64),
            path_px=path_px,
            pixel_size_um=pixel_size_um,
            image_au=image_au,
            cilium_label_mask=cilium_label_mask,
            current_label=current_label,
            nucleus_mask=nucleus_mask,
        )
        return generic_columns(descriptors, background)

    return estimator


def build_generic_minimal_estimator(parameters: dict) -> Callable[..., dict]:
    """Return a local-background-only distribution_shape callable.

    Parameters
    ----------
    parameters : dict
        The shared annulus parameters
        (:func:`~ciliascope.measurement.estimators.distribution_shape.helpers.parse_annulus_parameters`),
        validated here so a bad binding fails before any cilium is measured.

    Returns
    -------
    Callable[..., dict]
        Takes the per-cilium inputs as keyword arguments and returns
        the six local-background columns;
        it needs no intensity profile.
    """

    parsed = parse_annulus_parameters(parameters)

    def estimator(
        *,
        pixel_size_um: float,
        image_au: np.ndarray,
        cilium_label_mask: np.ndarray | None,
        current_label: int | None,
        nucleus_mask: np.ndarray | None,
    ) -> dict:
        background = sample_background(
            parsed,
            pixel_size_um=pixel_size_um,
            image_au=image_au,
            cilium_label_mask=cilium_label_mask,
            current_label=current_label,
            nucleus_mask=nucleus_mask,
        )
        return local_background_columns(background)

    return estimator


def sample_background(
    parsed: DistributionShapeAnnulusParameters,
    *,
    pixel_size_um: float,
    image_au: np.ndarray,
    cilium_label_mask: np.ndarray | None,
    current_label: int | None,
    nucleus_mask: np.ndarray | None,
) -> dict:
    """Sample the local-background annulus around one cilium."""

    return sample_local_background_for_label(
        image=image_au,
        cilium_label_mask=cilium_label_mask,
        current_label=current_label,
        nucleus_mask=nucleus_mask,
        pixel_size_um=pixel_size_um,
        inner_radius_um=parsed.inner_radius_um,
        outer_radius_um=parsed.outer_radius_um,
        separation_band_um=parsed.separation_band_um,
        min_pixels_for_valid_background=parsed.min_pixels_for_valid_background,
    )


def profile_descriptors(
    parsed: DistributionShapeAnnulusParameters,
    *,
    profile: np.ndarray,
    path_px: np.ndarray,
    pixel_size_um: float,
    image_au: np.ndarray,
    cilium_label_mask: np.ndarray | None,
    current_label: int | None,
    nucleus_mask: np.ndarray | None,
) -> tuple[dict, dict]:
    """Sample the background, then evaluate the profile descriptors.

    The background median enters the descriptors only when the annulus
    sample's status is ``"ok"``.

    Returns
    -------
    tuple of (dict, dict)
        ``(descriptors, background)``: the result of
        :func:`ciliascope.numerics.intensity.profile_stats.compute_intensity_profile_descriptors`
        and the annulus sample.
    """

    background = sample_background(
        parsed,
        pixel_size_um=pixel_size_um,
        image_au=image_au,
        cilium_label_mask=cilium_label_mask,
        current_label=current_label,
        nucleus_mask=nucleus_mask,
    )
    background_au = float(background["median_au"]) if background["status"] == "ok" else None
    descriptors = compute_intensity_profile_descriptors(
        profile, path_px, pixel_size_um, background_au, None,
    )
    return descriptors, background


def local_background_columns(background: dict) -> dict:
    """The six local-background columns every tier reports."""

    background_ok = background["status"] == "ok"
    return {
        "local_background_median_au": (
            float(background["median_au"]) if background_ok else None
        ),
        "local_background_n_pixels_sampled": int(background["n_pixels_sampled"]),
        "local_background_status": background["status"],
        "local_background_inner_radius_um": float(background["inner_radius_um_actual"]),
        "local_background_outer_radius_um": float(background["outer_radius_um_actual"]),
        "local_background_separation_band_um": float(
            background["separation_band_um_actual"]
        ),
    }


def generic_columns(descriptors: dict, background: dict) -> dict:
    """The generic-tier columns, in their declared order."""

    return {
        "intensity_cv": descriptors["cv"],
        "intensity_spatial_spread": descriptors["spatial_spread_normalized"],
        "ks_distance_from_uniform": descriptors["ks_distance_from_uniform"],
        "intensity_roughness_first_difference": descriptors["roughness_first_difference"],
        "intensity_roughness_shot_noise_companion": descriptors["roughness_shot_noise"],
        "length_fraction_above_background": descriptors["length_fraction_above_background"],
        "intensity_over_background_mean": descriptors["intensity_over_background_mean"],
        "intensity_over_background_max": descriptors["intensity_over_background_max"],
        **local_background_columns(background),
    }


def base_anchored_columns(descriptors: dict) -> dict:
    """The three moments measured from a known base, for the anchored tiers."""

    return {
        "intensity_first_moment_um_from_base": descriptors["first_moment_um_from_base"],
        "intensity_centroid_offset_from_midpoint_um": descriptors["centroid_offset_um"],
        "intensity_skewness_magnitude": descriptors["skewness_magnitude"],
    }
