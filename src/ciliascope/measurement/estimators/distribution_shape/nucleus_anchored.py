"""Nucleus-anchored distribution_shape estimator.

Anchored at the base endpoint the tip/base designation chose for the cilium
under measurement, from an accepted basal-body point, a trained base head's
point, or nucleus proximity, whichever decided. Adds base-anchored moment
columns to the generic-tier output:

  intensity_first_moment_um_from_base
  intensity_centroid_offset_from_midpoint_um
  intensity_skewness_magnitude   (Optional[float])

A base from nucleus proximity comes from the apical-pole heuristic, which can
pick the wrong end in confluent or irregular fields, and a model's point is
unreviewed. This tier therefore reports only the skewness magnitude, which
does not depend on which end is the base; the basal-body-anchored tier
reports the signed skewness when an accepted basal-body point is available.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ciliascope.measurement.estimators.distribution_shape.generic import (
    base_anchored_columns,
    generic_columns,
    profile_descriptors,
)
from ciliascope.measurement.estimators.distribution_shape.helpers import parse_annulus_parameters
from ciliascope.measurement.endpoint_matching import orient_profile_to_endpoint


def build_nucleus_anchored_estimator(parameters: dict) -> Callable[..., dict]:
    """Return the nucleus-anchored callable for one parameter binding.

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
        the generic-tier columns plus the three
        base-anchored moments, measured on the profile oriented from
        ``nucleus_base_endpoint_px``.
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
        nucleus_base_endpoint_px: np.ndarray,
    ) -> dict:
        oriented_path, oriented_profile = orient_profile_to_endpoint(
            path_px=path_px,
            profile=profile,
            base_endpoint_px=nucleus_base_endpoint_px,
        )
        descriptors, background = profile_descriptors(
            parsed,
            profile=oriented_profile,
            path_px=oriented_path,
            pixel_size_um=pixel_size_um,
            image_au=image_au,
            cilium_label_mask=cilium_label_mask,
            current_label=current_label,
            nucleus_mask=nucleus_mask,
        )
        return {
            **generic_columns(descriptors, background),
            **base_anchored_columns(descriptors),
        }

    return estimator
