"""Basal-body-anchored distribution_shape estimator.

Anchored at the cilium's accepted basal-body point, one a person placed or
accepted (``basal_body_base_endpoint_px``). Adds the signed skewness column
to the nucleus-anchored output:

  intensity_skewness_signed   (Optional[float])

The sign gives the direction of the heavy tail from this base (positive
toward the tip, negative toward the base). It is reported separately from
the magnitude so a consumer can trust the sign when this tier ran and fall
back to the magnitude otherwise.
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


def build_basal_body_anchored_estimator(parameters: dict) -> Callable[..., dict]:
    """Return the basal-body-anchored callable for one parameter binding.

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
        the nucleus-anchored columns plus
        ``intensity_skewness_signed``, measured on the profile oriented from
        ``basal_body_base_endpoint_px``.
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
        basal_body_base_endpoint_px: np.ndarray,
    ) -> dict:
        oriented_path, oriented_profile = orient_profile_to_endpoint(
            path_px=path_px,
            profile=profile,
            base_endpoint_px=basal_body_base_endpoint_px,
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
            "intensity_skewness_signed": descriptors["skewness_signed"],
        }

    return estimator
