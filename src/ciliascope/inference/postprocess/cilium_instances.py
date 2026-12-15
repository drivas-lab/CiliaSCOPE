"""Instance extraction and shape filtering for predicted cilium foreground.

Any cilium segmentation network ends in a boolean cilium-foreground mask.
This module turns that mask into a uint16 instance-labelled cilium mask
with one shared post-processing rule, so every cilium runner and every
benchmark or evaluation that scores "what the user sees" applies the same
area floor, shape rule and centerline gate:

- :func:`cilium_instances_from_binary` labels the foreground and applies
  the filter.
- :class:`CiliumInstanceFilter` names one filter setting in physical
  units, and :data:`DEFAULT_INSTANCE_FILTERS` holds the one filter runs
  start from and filtered predictions are scored under.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from skimage.measure import label as sklabel
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects

from ciliascope.inference.postprocess.object_area_units import um2_to_pixel_area
from ciliascope.measurement.estimators.centerline import (
    CenterlineExtractionError,
    trace_skeletonize_path,
)
from ciliascope.numerics.intensity.within_mask import mean_intensity_within_mask


@dataclass(frozen=True)
class CiliumInstanceFilter:
    """A named post-processing filter on predicted cilium instances.

    The raw instance count treats every connected component of the argmax
    foreground as a cilium, with no size or shape gate, so a speckle of a few
    foreground pixels counts the same as a filament. The prediction path the
    user runs instead passes that foreground through
    :func:`cilium_instances_from_binary`, whose unconditional area floor
    removes small components and whose permissive shape rule removes components
    that are both short and round. Scoring the filtered instances alongside the
    raw ones reports what a user with this filter configured actually sees,
    without disturbing the raw model-floor number.

    Attributes
    ----------
    name : str
        Non-empty name of the setting.
    min_object_area_um2 : float
        Area floor in µm², physical so the same floor holds at any
        acquisition scale.
    min_max_diameter_um : float
        Major-axis floor in µm of the short-and-round shape rule.
    min_aspect_ratio : float
        Dimensionless aspect-ratio floor of the shape rule; the rule is off
        unless both it and ``min_max_diameter_um`` are positive.
    min_mean_intensity : float
        Floor on the mean cilium-channel intensity inside the mask; left at
        zero it is off and needs no intensity image.

    Raises
    ------
    ValueError
        If ``name`` is empty.
    """

    name: str
    min_object_area_um2: float
    min_max_diameter_um: float = 0.0
    min_aspect_ratio: float = 0.0
    min_mean_intensity: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a cilium instance filter must carry a name")


# The cilium instance filter, fixed rather than tuned on held-out data, so a
# filtered score does not leak the test set it is measured on. The 0.80 um^2
# physical area floor is the validated primary precision lever (removing small
# speckles unconditionally). The shape rule is off (0.0): a short-and-round rule
# at a 0.50 um major-axis floor and aspect ratio 3.0 can never fire on a region
# that passed the area floor, since any 2D region of area >= 0.80 um^2 has major
# axis >= 2 * sqrt(0.80 / pi) ~= 1.009 um > 0.50 um. A caller can still request
# a higher major-axis floor.
DEFAULT_INSTANCE_FILTERS: tuple[CiliumInstanceFilter, ...] = (
    CiliumInstanceFilter(
        name="filtered",
        min_object_area_um2=0.80,
        min_max_diameter_um=0.0,
        min_aspect_ratio=0.0,
    ),
)


def one_connected_piece_per_cilium_label(labels: np.ndarray) -> np.ndarray:
    """Give each disconnected piece of a predicted cilium label a label of its own.

    A cilium is one 8-connected piece: its length is measured along one
    centerline, and measurement refuses a stored package whose cilium mask
    holds a label in pieces. The runners in this package cannot return
    such a label (:func:`cilium_instances_from_binary` numbers connected
    regions), but a label image is stored on the word of whichever runner
    produced it, so the rule every stored mask is read under is applied
    to it first: the largest piece keeps the label and each other piece
    takes a new one above the highest in the image.

    Parameters
    ----------
    labels : np.ndarray
        Predicted cilium label image.

    Returns
    -------
    np.ndarray
        The array it was given when every label is already one piece,
        and otherwise a ``uint16`` copy.

    Raises
    ------
    ValueError
        From the label-range check when the new labels do not fit
        ``uint16``.
    """

    # Imported here because the instance-edit package brings scikit-image's
    # segmentation module with it, which the runners do not otherwise load.
    from ciliascope.data.label_dtype import ensure_uint16_label_range
    from ciliascope.instance_edit.normalize import split_multicomponent_ids

    array = np.asarray(labels)
    split, records = split_multicomponent_ids(array)
    if not records:
        return array
    return ensure_uint16_label_range(split, source="cilium pieces given separate labels")


def _remove_cilia_objects_smaller_than(binary: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components with area smaller than ``min_size`` pixels."""

    try:
        # scikit-image 0.26 names the inclusive threshold max_size:
        # max_size=N-1 removes every component smaller than N pixels.
        return remove_small_objects(binary, max_size=min_size - 1)
    except TypeError as max_size_error:
        try:
            # scikit-image 0.24/0.25 use min_size, which retains components
            # with area >= N and removes components smaller than N.
            return remove_small_objects(binary, min_size=min_size)
        except TypeError as min_size_error:
            raise max_size_error from min_size_error


def cilium_instances_from_binary(
    binary: np.ndarray,
    *,
    pixel_size_um: float,
    min_max_diameter_um: float,
    min_aspect_ratio: float,
    min_object_area_um2: float,
    intensity_image: np.ndarray | None = None,
    min_mean_intensity: float = 0.0,
) -> np.ndarray:
    """Label and filter a binary cilium mask into a uint16 instance mask.

    The caller owns the class-to-binary step because each network spells the
    cilium class at a different index. Components smaller than the area
    floor are removed, the rest are labelled with scikit-image's default
    full (8-) connectivity, and each region then passes, in order, the
    shape rule, the intensity floor and the centerline gate.

    Parameters
    ----------
    binary : np.ndarray
        Cilium foreground; cast to bool.
    pixel_size_um : float
        Pixel size in micrometres, used for both µm-to-pixel conversions.
    min_max_diameter_um : float
        Major-axis floor in µm of the shape rule.
    min_aspect_ratio : float
        Aspect-ratio floor of the shape rule. The rule runs only when both
        floors are positive, and drops a region whose major axis is below
        the floor *and* whose major/minor ratio (minor axis floored at one
        pixel) is below ``min_aspect_ratio``.
    min_object_area_um2 : float
        Area floor in µm², converted to a whole-pixel count by
        :func:`~ciliascope.inference.postprocess.object_area_units.um2_to_pixel_area`;
        components with fewer pixels are removed. The conversion happens
        here so every cilium runner shares one conversion site and the
        same physical floor holds at any acquisition scale.
    intensity_image : np.ndarray | None
        Cilium-channel intensity, same shape as ``binary``; needed only
        when ``min_mean_intensity`` is positive.
    min_mean_intensity : float
        Floor on the mean intensity inside each region; 0 disables it.

    Returns
    -------
    np.ndarray
        ``uint16`` instance mask, survivors numbered from 1 in
        scikit-image region order.

    Raises
    ------
    ValueError
        If ``intensity_image`` has a different shape, or is missing while
        ``min_mean_intensity`` is positive; also from the area conversion
        for an invalid pixel size or area.
    TypeError
        From the area conversion when ``pixel_size_um`` or
        ``min_object_area_um2`` is not a real number.
    RuntimeError
        If more than 65535 instances survive.

    Warns
    -----
    UserWarning
        When regions with no extractable centerline were dropped.
    """

    binary = np.asarray(binary, dtype=bool)
    min_object_area_px = um2_to_pixel_area(min_object_area_um2, pixel_size_um)
    if min_object_area_px > 0:
        binary = _remove_cilia_objects_smaller_than(binary, min_object_area_px)
    labels = sklabel(binary)
    if intensity_image is not None:
        intensity_image = np.asarray(intensity_image)
        if intensity_image.shape != labels.shape:
            raise ValueError(
                "intensity_image shape must match mask shape: "
                f"{intensity_image.shape} vs {labels.shape}"
            )
    min_major_px = float(min_max_diameter_um) / pixel_size_um
    apply_shape_gate = float(min_max_diameter_um) > 0.0 and float(min_aspect_ratio) > 0.0
    filtered = np.zeros_like(labels, dtype=np.int32)
    next_id = 0
    dropped_degenerate: list[int] = []
    uint16_max = int(np.iinfo(np.uint16).max)
    for region in regionprops(labels):
        min_row, min_col, max_row, max_col = region.bbox
        region_slice = (slice(min_row, max_row), slice(min_col, max_col))
        region_mask = region.image
        if apply_shape_gate:
            aspect = region.axis_major_length / max(region.axis_minor_length, 1)
            if region.axis_major_length < min_major_px and aspect < min_aspect_ratio:
                continue
        if min_mean_intensity > 0.0:
            if intensity_image is None:
                raise ValueError(
                    "intensity_image is required when min_mean_intensity is positive"
                )
            mean_intensity = mean_intensity_within_mask(
                np.asarray(intensity_image[region_slice], dtype=np.float64), region_mask
            )
            if mean_intensity < min_mean_intensity:
                continue
        # Drop a region whose mask admits no endpoint-to-endpoint
        # centerline (it thins to a single skeleton pixel, a closed loop,
        # or has too few endpoints): it cannot be measured and would fail
        # the export centerline gate anyway. Calling the same extractor
        # the export gate uses keeps one definition of degeneracy.
        try:
            trace_skeletonize_path(region_mask, pixel_size_um=pixel_size_um)
        except CenterlineExtractionError:
            dropped_degenerate.append(int(region.label))
            continue
        next_id += 1
        if next_id > uint16_max:
            raise RuntimeError(
                "Cilium post-processing produced more than 65535 cilium "
                "instances, which cannot be represented in the uint16 mask "
                "contract; use stricter filter settings before exporting "
                "predictions."
            )
        filtered[region_slice][region_mask] = next_id
    if dropped_degenerate:
        warnings.warn(
            f"Dropped {len(dropped_degenerate)} predicted cilium "
            "region(s) with no extractable centerline (each thins to a "
            "single point, a closed loop, or lacks two endpoints); these "
            "could not seed a measurable annotation.",
            stacklevel=2,
        )
    return filtered.astype(np.uint16)
