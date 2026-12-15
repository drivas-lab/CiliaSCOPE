"""Local crop helpers for prompted instance inference.

Click-add runs a model on a square crop around the clicked point and keeps
the predicted instance nearest the click.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.data.label_geometry import label_centroids


@dataclass(frozen=True)
class LocalPromptCrop:
    """Square crops around a click and their placement in the full image.

    Attributes
    ----------
    images : tuple[np.ndarray, ...]
        One ``(crop_size_px, crop_size_px)`` crop per input image, zero
        outside the image.
    origin_yx : tuple[int, int]
        Full-image ``(row, col)`` of the crop's top-left pixel; may be
        negative.
    click_yx_in_crop : tuple[float, float]
        The click in crop coordinates.
    full_shape : tuple[int, int]
        Shape of the full input images.
    """

    images: tuple[np.ndarray, ...]
    origin_yx: tuple[int, int]
    click_yx_in_crop: tuple[float, float]
    full_shape: tuple[int, int]


def crop_around_click(
    images: tuple[np.ndarray, ...],
    *,
    click_yx: tuple[float, float],
    crop_size_px: int = 256,
) -> LocalPromptCrop:
    """Return square image crops centered on ``click_yx`` with zero padding.

    The crop origin is the click rounded half up on each axis minus
    ``crop_size_px // 2``.

    Parameters
    ----------
    images : tuple[np.ndarray, ...]
        2-D images of one shape.
    click_yx : tuple[float, float]
        Clicked ``(row, col)`` in full-image pixels.
    crop_size_px : int
        Side of the square crop in pixels.

    Returns
    -------
    LocalPromptCrop
        The crops, in input dtype, and their placement.

    Raises
    ------
    ValueError
        If no image is given, ``crop_size_px`` is not positive,
        ``click_yx`` does not have two entries, or the images are not 2-D
        or differ in shape.
    """

    arrays = tuple(np.asarray(image) for image in images)
    if not arrays:
        raise ValueError("at least one input image is required")
    if crop_size_px <= 0:
        raise ValueError("crop_size_px must be positive")
    if len(click_yx) != 2:
        raise ValueError("click_yx must contain row and column coordinates")
    full_shape = _validate_image_shapes(arrays)
    half = int(crop_size_px) // 2
    click_row = float(click_yx[0])
    click_col = float(click_yx[1])
    origin_y = _round_half_up(click_row) - half
    origin_x = _round_half_up(click_col) - half
    crops = tuple(
        _crop_with_padding(
            image,
            origin_yx=(origin_y, origin_x),
            crop_size_px=int(crop_size_px),
        )
        for image in arrays
    )
    return LocalPromptCrop(
        images=crops,
        origin_yx=(origin_y, origin_x),
        click_yx_in_crop=(click_row - origin_y, click_col - origin_x),
        full_shape=full_shape,
    )


def select_nearest_instance_to_click(
    labels: np.ndarray,
    *,
    click_yx_in_crop: tuple[float, float],
) -> np.ndarray | None:
    """Return the label mask whose centroid is nearest the clicked point.

    Distance is Euclidean in pixels; a tie goes to the smaller label.

    Parameters
    ----------
    labels : np.ndarray
        2-D label image, 0 is background.
    click_yx_in_crop : tuple[float, float]
        The click in the same pixel coordinates as ``labels``.

    Returns
    -------
    np.ndarray | None
        Boolean mask of the nearest label; ``None`` when there is no label.

    Raises
    ------
    ValueError
        If ``labels`` is not 2-D or ``click_yx_in_crop`` does not have two
        entries.
    """

    label_array = np.asarray(labels)
    if label_array.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    if len(click_yx_in_crop) != 2:
        raise ValueError(
            "click_yx_in_crop must contain row and column coordinates"
        )
    centroids = label_centroids(label_array)
    positive_labels = tuple(sorted(centroids))
    if not positive_labels:
        return None
    click = np.asarray(click_yx_in_crop, dtype=np.float64)
    best_label: int | None = None
    best_distance: float | None = None
    for label in positive_labels:
        centroid = np.asarray(centroids[label], dtype=np.float64)
        distance = float(np.sum((centroid - click) ** 2))
        if best_distance is None or (distance, label) < (best_distance, best_label):
            best_distance = distance
            best_label = label
    if best_label is None:
        return None
    return label_array == best_label


def _validate_image_shapes(images: tuple[np.ndarray, ...]) -> tuple[int, int]:
    shape = images[0].shape
    if len(shape) != 2:
        raise ValueError("input images must be 2-D")
    for image in images[1:]:
        if image.shape != shape:
            raise ValueError(
                "all prompt input images must share shape; got "
                f"{shape} and {image.shape}"
            )
    return (int(shape[0]), int(shape[1]))


def _crop_with_padding(
    image: np.ndarray,
    *,
    origin_yx: tuple[int, int],
    crop_size_px: int,
) -> np.ndarray:
    origin_y, origin_x = origin_yx
    crop = np.zeros((crop_size_px, crop_size_px), dtype=image.dtype)
    src_y0 = max(0, origin_y)
    src_x0 = max(0, origin_x)
    src_y1 = min(image.shape[0], origin_y + crop_size_px)
    src_x1 = min(image.shape[1], origin_x + crop_size_px)
    if src_y0 >= src_y1 or src_x0 >= src_x1:
        return crop
    dst_y0 = src_y0 - origin_y
    dst_x0 = src_x0 - origin_x
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    crop[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return crop


def _round_half_up(value: float) -> int:
    return int(np.floor(float(value) + 0.5))
