"""Shared image normalization for the segmentation model's input.

Notes
-----
A segmentation network must be fed the same input distribution at training
and at inference, or it is served off the distribution it learned. This
module is the single home for the numpy transforms of every supported scheme,
so the training-bundle builder
(:mod:`ciliascope.training.release.package_bundle`) and the conditioned
cilium inference runner apply identical math:

* ``per_image_percentile`` (default) is per-channel, per-image: clip each
  channel to its own low/high percentiles and rescale to the unit interval.
  Removes per-image and per-microscope intensity scale, which is what a
  corpus spanning microscopes with batch effects needs.
* ``dataset_zscore`` is per-channel standardization against statistics fitted
  once over the training set and stored with the model, for users with
  calibrated single-scope intensity data.
* ``integer_dtype_max`` scales integer images by their dtype maximum and
  passes floats through.

The scheme identifiers and config-name mapping those transforms key off are
contract data shared with the training job spec and the model artifact, so
they live in :mod:`ciliascope.contracts.image_normalization` and are imported
here. This module owns the numpy implementations and nothing else.

The transform touches only the model's input. Measurement reads raw channel
values, so nothing biological is rescaled away.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ciliascope.contracts.image_normalization import (
    CONFIG_SCHEME_NAMES,
    DATASET_ZSCORE_CONFIG_NAME,
    DATASET_ZSCORE_SCHEME,
    DEFAULT_PERCENTILE_PARAMS,
    INTEGER_DTYPE_MAX_SCHEME,
    PER_IMAGE_PERCENTILE_CONFIG_NAME,
    PER_IMAGE_PERCENTILE_SCHEME,
    scheme_id_for_config_name,
)

__all__ = [
    "CONFIG_SCHEME_NAMES",
    "DATASET_ZSCORE_CONFIG_NAME",
    "DATASET_ZSCORE_SCHEME",
    "DEFAULT_PERCENTILE_PARAMS",
    "INTEGER_DTYPE_MAX_SCHEME",
    "PER_IMAGE_PERCENTILE_CONFIG_NAME",
    "PER_IMAGE_PERCENTILE_SCHEME",
    "apply_image_normalization",
    "normalize_dataset_zscore",
    "normalize_integer_dtype_max",
    "normalize_per_image_percentile",
    "normalize_per_image_percentile_with_bounds",
    "scheme_id_for_config_name",
    "percentile_channel_bounds",
]

# Denominator floor that keeps a flat channel (zero dynamic range or zero
# fitted std) from dividing by zero.
_RANGE_FLOOR = 1e-6


def _normalize_channel_percentile(
    channel: np.ndarray, low_percentile: float, high_percentile: float
) -> np.ndarray:
    low, high = np.percentile(channel, [low_percentile, high_percentile])
    return _normalize_channel_with_bounds(channel, low=low, high=high)


def _normalize_channel_with_bounds(channel: np.ndarray, *, low: float, high: float) -> np.ndarray:
    channel = channel.astype(np.float32)
    rescaled = (channel - low) / max(high - low, _RANGE_FLOOR)
    return np.clip(rescaled, 0.0, 1.0).astype(np.float32, copy=False)


def percentile_channel_bounds(
    image: np.ndarray, *, low_percentile: float, high_percentile: float
) -> tuple[tuple[float, float], ...]:
    """Return per-channel percentile bounds for a CHW image.

    Parameters
    ----------
    image : numpy.ndarray
        Image shaped ``(C, H, W)``.
    low_percentile, high_percentile : float
        Percentiles in ``[0, 100]``.

    Returns
    -------
    tuple of (float, float)
        One ``(low, high)`` pair per channel, from ``numpy.percentile`` with
        its default linear interpolation.

    Raises
    ------
    ValueError
        If the image is not 3-D.
    """

    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"percentile bounds expect a (C, H, W) image, got ndim={array.ndim}")
    bounds: list[tuple[float, float]] = []
    for channel in array:
        low, high = np.percentile(channel, [low_percentile, high_percentile])
        bounds.append((low, high))
    return tuple(bounds)


def normalize_per_image_percentile_with_bounds(
    image: np.ndarray, *, bounds: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Clip-and-rescale a CHW image using precomputed per-channel bounds.

    Parameters
    ----------
    image : numpy.ndarray
        Image shaped ``(C, H, W)``.
    bounds : sequence of (float, float)
        One ``(low, high)`` pair per channel.

    Returns
    -------
    numpy.ndarray
        ``float32`` image, each channel ``(x - low) / max(high - low, 1e-6)``
        clipped to ``[0, 1]``.

    Raises
    ------
    ValueError
        If the image is not 3-D or ``bounds`` has another length than the
        channel count.
    """

    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(
            f"percentile normalization expects a (C, H, W) image, got ndim={array.ndim}"
        )
    if len(bounds) != int(array.shape[0]):
        raise ValueError(
            "percentile bounds must carry one low/high pair per channel: "
            f"image has {array.shape[0]} channels, got {len(bounds)}"
        )
    return np.stack(
        [
            _normalize_channel_with_bounds(channel, low=low, high=high)
            for channel, (low, high) in zip(array, bounds, strict=True)
        ],
        axis=0,
    )


def normalize_per_image_percentile(
    image: np.ndarray, *, low_percentile: float, high_percentile: float
) -> np.ndarray:
    """Per-channel per-image percentile clip-and-rescale of a CHW image.

    Each channel is rescaled by its own ``[low_percentile, high_percentile]``
    range, independently of the others, so a channel's intensity scale does
    not leak across channels.

    Parameters
    ----------
    image : numpy.ndarray
        Image shaped ``(C, H, W)``.
    low_percentile, high_percentile : float
        Percentiles in ``[0, 100]``.

    Returns
    -------
    numpy.ndarray
        As :func:`normalize_per_image_percentile_with_bounds` with the bounds
        of :func:`percentile_channel_bounds`.

    Raises
    ------
    ValueError
        If the image is not 3-D.
    """

    return normalize_per_image_percentile_with_bounds(
        image,
        bounds=percentile_channel_bounds(
            image,
            low_percentile=low_percentile,
            high_percentile=high_percentile,
        ),
    )


def normalize_dataset_zscore(
    image: np.ndarray,
    *,
    channel_means: Sequence[float],
    channel_stds: Sequence[float],
) -> np.ndarray:
    """Per-channel standardization against fixed dataset statistics.

    Parameters
    ----------
    image : numpy.ndarray
        Image shaped ``(C, H, W)``.
    channel_means, channel_stds : sequence of float
        Statistics fitted once over the training set and stored with the
        model, one per channel.

    Returns
    -------
    numpy.ndarray
        ``float32`` image of ``(x - mean) / std``, computed in ``float64``.
        A channel whose fitted std is below ``1e-6`` (a flat channel) is set
        to zero rather than divided by zero.

    Raises
    ------
    ValueError
        If the image is not 3-D or the statistics do not carry one value per
        channel.
    """

    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"z-score normalization expects a (C, H, W) image, got ndim={array.ndim}")
    means = np.asarray(channel_means, dtype=np.float64)
    stds = np.asarray(channel_stds, dtype=np.float64)
    if means.shape != (array.shape[0],) or stds.shape != (array.shape[0],):
        raise ValueError(
            "z-score statistics must carry one mean and one std per channel: "
            f"image has {array.shape[0]} channels, got {means.shape[0]} means "
            f"and {stds.shape[0]} stds"
        )
    safe_stds = np.where(stds < _RANGE_FLOOR, 1.0, stds)
    standardized = (array.astype(np.float64) - means[:, None, None]) / safe_stds[:, None, None]
    # A channel with no dynamic range carries no information; centre it to zero
    # rather than leaving the un-divided (x - mean) magnitude in the tensor.
    flat = stds < _RANGE_FLOOR
    if np.any(flat):
        standardized[flat] = 0.0
    return standardized.astype(np.float32, copy=False)


def normalize_integer_dtype_max(image: np.ndarray) -> np.ndarray:
    """Scale integer images by their dtype maximum; pass floats through.

    Reproduces the preprocessing a model recorded under this scheme was
    trained with, so it is served on its training distribution. The scheme
    takes no parameters.

    Parameters
    ----------
    image : numpy.ndarray

    Returns
    -------
    numpy.ndarray
        ``float32``; an integer image divided by ``numpy.iinfo(dtype).max``,
        any other image cast unchanged.
    """

    array = np.asarray(image)
    if np.issubdtype(array.dtype, np.integer):
        return array.astype(np.float32) / float(np.iinfo(array.dtype).max)
    return array.astype(np.float32, copy=False)


def apply_image_normalization(
    image: np.ndarray, *, scheme: str, params: dict[str, object]
) -> np.ndarray:
    """Dispatch to the named normalization scheme with its stored parameters.

    Parameters
    ----------
    image : numpy.ndarray
    scheme : str
        A versioned scheme identifier from
        :mod:`ciliascope.contracts.image_normalization`.
    params : dict
        ``low_percentile`` and ``high_percentile`` for the percentile scheme,
        ``channel_means`` and ``channel_stds`` for the z-score scheme;
        ignored by the dtype-maximum scheme.

    Returns
    -------
    numpy.ndarray
        The normalized ``float32`` image.

    Raises
    ------
    ValueError
        For an unknown scheme.
    KeyError
        If ``params`` lacks a key the scheme needs.
    """

    if scheme == INTEGER_DTYPE_MAX_SCHEME:
        return normalize_integer_dtype_max(image)
    if scheme == PER_IMAGE_PERCENTILE_SCHEME:
        return normalize_per_image_percentile(
            image,
            low_percentile=float(params["low_percentile"]),
            high_percentile=float(params["high_percentile"]),
        )
    if scheme == DATASET_ZSCORE_SCHEME:
        return normalize_dataset_zscore(
            image,
            channel_means=list(params["channel_means"]),  # type: ignore[arg-type]
            channel_stds=list(params["channel_stds"]),  # type: ignore[arg-type]
        )
    raise ValueError(
        f"unknown image normalization scheme {scheme!r}; expected one of "
        f"{{{INTEGER_DTYPE_MAX_SCHEME!r}, {PER_IMAGE_PERCENTILE_SCHEME!r}, "
        f"{DATASET_ZSCORE_SCHEME!r}}}"
    )
