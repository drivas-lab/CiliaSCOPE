"""Background-annulus sampler wrapper for distribution-shape estimation."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from ciliascope.numerics.intensity.background import background_annulus_median_for_label


def sample_local_background_for_label(
    image: np.ndarray,
    cilium_label_mask: np.ndarray,
    current_label: int,
    nucleus_mask: np.ndarray | None,
    pixel_size_um: float,
    inner_radius_um: float,
    outer_radius_um: float,
    separation_band_um: float,
    min_pixels_for_valid_background: int,
) -> dict:
    """Validate the inputs and run the label-based annulus sampler.

    The integer instance-label mask and the current cilium label go to
    :func:`ciliascope.numerics.intensity.background.background_annulus_median_for_label`,
    which derives the cilium boundary and the exclusion of every other label
    from the label image, so no per-cilium boolean masks are assembled here.

    Parameters
    ----------
    image : np.ndarray
        2-D finite channel image.
    cilium_label_mask : np.ndarray
        Integer cilium-instance label image of the same shape.
    current_label : int
        The cilium whose annulus is sampled.
    nucleus_mask : np.ndarray or None
        Boolean nucleus mask of the same shape, passed to the sampler.
    pixel_size_um : float
        Pixel size in micrometres.
    inner_radius_um, outer_radius_um, separation_band_um : float
        Annulus geometry in micrometres.
    min_pixels_for_valid_background : int
        Positive count of annulus pixels below which the median is not
        estimable.

    Returns
    -------
    dict
        The sampler's result.

    Raises
    ------
    TypeError
        If ``min_pixels_for_valid_background`` is not an int, the label mask
        is not integer, or the nucleus mask is not boolean.
    ValueError
        If the image is not 2-D or not finite, a shape differs from the
        image's, or ``min_pixels_for_valid_background`` is not positive.
    """

    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D array, got shape {image.shape}")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    if not isinstance(min_pixels_for_valid_background, Integral) or isinstance(
        min_pixels_for_valid_background, bool
    ):
        raise TypeError(
            "min_pixels_for_valid_background must be an int, got "
            f"{type(min_pixels_for_valid_background).__name__}"
        )
    min_pixels_for_valid_background = int(min_pixels_for_valid_background)
    if min_pixels_for_valid_background <= 0:
        raise ValueError(
            "min_pixels_for_valid_background must be positive, got "
            f"{min_pixels_for_valid_background}"
        )
    if cilium_label_mask.shape != image.shape:
        raise ValueError(
            f"cilium_label_mask shape {cilium_label_mask.shape} "
            f"must equal image shape {image.shape}"
        )
    if not np.issubdtype(cilium_label_mask.dtype, np.integer):
        raise TypeError(
            f"cilium_label_mask must have an integer dtype, got {cilium_label_mask.dtype}"
        )
    if nucleus_mask is not None:
        if nucleus_mask.dtype != bool:
            raise TypeError(f"nucleus_mask must have dtype bool, got {nucleus_mask.dtype}")
        if nucleus_mask.shape != image.shape:
            raise ValueError(
                f"nucleus_mask shape {nucleus_mask.shape} must equal "
                f"image shape {image.shape}"
            )

    label_mask_i64 = np.asarray(cilium_label_mask, dtype=np.int64)

    return background_annulus_median_for_label(
        image,
        label_mask_i64,
        current_label,
        nucleus_mask,
        pixel_size_um=pixel_size_um,
        inner_radius_um=inner_radius_um,
        outer_radius_um=outer_radius_um,
        separation_band_um=separation_band_um,
        min_pixels_for_valid_background=min_pixels_for_valid_background,
    )
