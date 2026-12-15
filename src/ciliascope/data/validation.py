"""Dataset validation and physical-scale helpers.

The pixel-size calibration readers and cross-source agreement logic live in
:mod:`ciliascope.io.calibration.pixel_size_calibration`.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import ndimage


def validate_sample_image(img: np.ndarray, expected_channels: int) -> np.ndarray:
    """Validate a CHW sample-package image without changing its values.

    Parameters
    ----------
    img : numpy.ndarray
        Image shaped ``(C, H, W)``.
    expected_channels : int
        Required ``C``.

    Returns
    -------
    numpy.ndarray
        ``img`` as an array, values unchanged.

    Raises
    ------
    ValueError
        If the image is not 3-D, has another channel count, has a dtype that
        is neither integer nor floating, or holds a non-finite value.
    """
    array = np.asarray(img)
    if array.ndim != 3:
        raise ValueError(f"image dimensions must be (C, H, W), got ndim={array.ndim}")
    if array.shape[0] != expected_channels:
        raise ValueError(
            f"expected {expected_channels} channel image, got {array.shape[0]} channels"
        )
    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError(f"image must use a real numeric dtype, got {array.dtype}")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise ValueError("image contains non-finite values")
    return array


def validate_mask(
    mask: np.ndarray,
    valid_labels: set[int],
    image_shape_hw: tuple[int, int],
) -> np.ndarray:
    """Validate a 2-D integer label mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Label mask shaped ``(H, W)``.
    valid_labels : set of int
        Every value the mask may hold.
    image_shape_hw : tuple of int
        The image's ``(H, W)``, which the mask must equal.

    Returns
    -------
    numpy.ndarray
        ``mask``, unchanged.

    Raises
    ------
    ValueError
        If the mask is not 2-D, does not match ``image_shape_hw``, is not
        integer-typed, or holds a value outside ``valid_labels``.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask dimensions must be (H, W), got ndim={mask.ndim}")
    if mask.shape != image_shape_hw:
        raise ValueError(
            f"mask shape {mask.shape} does not match image shape {image_shape_hw}"
        )
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"mask must use an integer dtype, got {mask.dtype}")
    unique = set(np.unique(mask).tolist())
    unexpected = sorted(unique - valid_labels)
    if unexpected:
        raise ValueError(f"mask contains unexpected labels: {unexpected}")
    return mask


def validate_class_index_labels(
    labels,
    *,
    num_classes: int,
    ignore_index: int = -100,
    require_valid_label: bool = True,
) -> None:
    """Validate segmentation class indices for training or loss computation.

    Parameters
    ----------
    labels : array_like or torch.Tensor
        Class indices. A tensor is checked with torch operations, without a
        copy to NumPy; torch is consulted only if it is already imported.
    num_classes : int
        Valid indices are ``0 .. num_classes - 1``.
    ignore_index : int
        Value exempt from the range check.
    require_valid_label : bool
        Also reject labels in which every value is ``ignore_index``.

    Raises
    ------
    ValueError
        If ``num_classes < 1``, the labels are not integer-typed, no valid
        label is present while one is required, or an index other than
        ``ignore_index`` lies outside ``[0, num_classes)``; the message gives
        the smallest and largest offending values.
    """
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")

    torch = sys.modules.get("torch")
    if torch is not None and isinstance(labels, torch.Tensor):
        _validate_torch_class_index_labels(
            labels,
            num_classes=num_classes,
            ignore_index=ignore_index,
            require_valid_label=require_valid_label,
        )
        return

    array = np.asarray(labels)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"segmentation labels must use an integer dtype, got {array.dtype}")

    valid_mask = array != ignore_index
    if require_valid_label and not np.any(valid_mask):
        raise ValueError("segmentation labels must contain at least one valid label")

    invalid = ((array < 0) | (array >= num_classes)) & valid_mask
    if np.any(invalid):
        bad_values = array[invalid]
        bad_min = int(np.min(bad_values))
        bad_max = int(np.max(bad_values))
        raise ValueError(
            "segmentation labels contain out-of-range labels "
            f"for {num_classes} classes: observed [{bad_min}, {bad_max}]"
        )


def _validate_torch_class_index_labels(
    labels,
    *,
    num_classes: int,
    ignore_index: int,
    require_valid_label: bool,
) -> None:
    dtype = labels.dtype
    is_floating = bool(getattr(dtype, "is_floating_point", False))
    is_complex = bool(getattr(dtype, "is_complex", False))
    if not is_floating and not is_complex:
        valid_mask = labels != ignore_index
        if require_valid_label and not bool(valid_mask.any().item()):
            raise ValueError("segmentation labels must contain at least one valid label")

        invalid = ((labels < 0) | (labels >= num_classes)) & valid_mask
        if bool(invalid.any().item()):
            bad_values = labels[invalid]
            bad_min = int(bad_values.min().item())
            bad_max = int(bad_values.max().item())
            raise ValueError(
                "segmentation labels contain out-of-range labels "
                f"for {num_classes} classes: observed [{bad_min}, {bad_max}]"
            )
        return

    raise ValueError(f"segmentation labels must use an integer dtype, got {labels.dtype}")


def resample_to_spacing(
    array: np.ndarray,
    source_spacing: float,
    target_spacing: float,
    is_mask: bool,
) -> np.ndarray:
    """Resample a CHW image or HW mask to a common pixel spacing.

    Parameters
    ----------
    array : numpy.ndarray
        Image shaped ``(C, H, W)`` or mask shaped ``(H, W)``; channels are
        never resampled.
    source_spacing, target_spacing : float
        Pixel sizes in the same unit; both must be positive.
    is_mask : bool
        Resample with nearest neighbour (``scipy.ndimage.zoom`` order 0, no
        prefilter) and keep the input dtype; otherwise linear (order 1) and
        return ``float32``.

    Returns
    -------
    numpy.ndarray
        Spatial axes scaled by ``source_spacing / target_spacing``, with the
        output shape rounded as ``scipy.ndimage.zoom`` rounds it.

    Raises
    ------
    ValueError
        If a spacing is not positive or the array is neither 2-D nor 3-D.
    """
    if source_spacing <= 0 or target_spacing <= 0:
        raise ValueError("source_spacing and target_spacing must be positive")

    scale = source_spacing / target_spacing
    if array.ndim == 3:
        zoom_factors = (1.0, scale, scale)
    elif array.ndim == 2:
        zoom_factors = (scale, scale)
    else:
        raise ValueError(f"expected 2D mask or 3D image, got ndim={array.ndim}")

    order = 0 if is_mask else 1
    resampled = ndimage.zoom(array, zoom=zoom_factors, order=order, prefilter=not is_mask)
    if is_mask:
        return resampled.astype(array.dtype, copy=False)
    return resampled.astype(np.float32, copy=False)
