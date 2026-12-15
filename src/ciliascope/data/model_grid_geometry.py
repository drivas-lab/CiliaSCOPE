"""Coordinates between a native image and nnU-Net's preprocessed case grid.

Notes
-----
nnU-Net never runs a network on the image as it was acquired. Its
preprocessor transposes the case by the plan's ``transpose_forward``, crops it
to the stored ``bbox_used_for_cropping``, and resamples it to the
configuration's target spacing. Every per-pixel output of the network (the
segmentation logits and any auxiliary head) lives on that resampled grid, so
anything decoded from a head has to be carried back to native pixels before a
person can see it, and any native mask that a head is read against has to be
carried onto the grid first.

This module holds both directions for one case:

* :func:`resample_case_labels_to_model_geometry` replays transpose -> crop ->
  label-safe resample on a native label map, with the case's own segmentation
  resampler, so the labels land on exactly the grid the preprocessed image and
  segmentation occupy.
* :func:`map_point_to_model_geometry` carries a native point onto the grid by
  permuting, shifting by the crop origin, and scaling with the pixel-centre
  convention ``(shifted + 0.5) * target / cropped - 0.5``.
* :func:`map_model_pixel_to_native` carries a grid *pixel* back to native
  pixel coordinates using the exact inverse pixel-centre convention
  ``(g + 0.5) * cropped / target - 0.5``, so forward and inverse coordinate
  maps are exact inverses (before optional clamping to the native image bounds).

Nothing here imports nnU-Net: the resampler is passed in as a callable, so the
bookkeeping is testable against the real resampler without making this module
depend on it.

nnU-Net's label-safe resampler at its default order 1 resizes one indicator
image per label over the whole field and gives each output pixel the highest
label whose interpolated indicator reaches one half. On a field of a few
hundred cilia that is a few hundred whole-field resizes, about 48 s for 300
cilia on a 2000 x 2400 field. A bilinear resize reads each output pixel from
the two input pixels either side of its sample point on each axis, so labels
far enough apart never meet in one output pixel's reads. They are resampled
together, as one indicator per group of mutually distant labels, by the same
resampler called on that indicator, which returns the same value at every
pixel as it does for each label alone; the label at a pixel is read from the
group's labels next to the sample point. The result is equal pixel for pixel
to the label-by-label resample and takes a handful of resizes.

A case already at the target spacing has the same cropped and target shape,
and nnU-Net's resampler returns such a map unchanged, so its labels are taken
as they are and neither the grouped nor the single-call resample runs. Most
cases of the lab corpus are acquired at the target spacing, and the
auxiliary-head trainer moves every case's masks onto the grid once per run,
before its loaders start.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy import ndimage

# Labels resampled in one group are at least this many pixels apart (in the
# largest per-axis gap between their bounding boxes). Two output reads of a
# bilinear resize span adjacent input pixels, and the label of an output pixel
# is read within one pixel of its sample point, so a gap of three already keeps
# a group's labels out of each other's reads; four leaves a pixel to spare.
_GROUP_SEPARATION_PX = 4


def spatial_crop_slices(
    bbox_used_for_cropping: Sequence[Sequence[int]],
) -> tuple[slice, ...]:
    """Slices that apply nnU-Net's stored crop box to a spatial volume.

    Parameters
    ----------
    bbox_used_for_cropping : sequence of sequence of int
        One ``[lower, upper]`` pair per spatial axis, as ``crop_to_nonzero``
        recorded it.

    Returns
    -------
    tuple of slice
        ``slice(max(0, lower), upper)`` per axis. The stored box lies within
        the array (it is a crop, never a pad); the clamp keeps a negative
        lower bound from indexing from the far end.
    """
    return tuple(
        slice(max(0, int(lower)), int(upper)) for lower, upper in bbox_used_for_cropping
    )


def model_grid_pixel_size_um(target_spacing: Sequence[float]) -> float:
    """The in-plane pixel size of a configuration's grid, in micrometres.

    Parameters
    ----------
    target_spacing : sequence of float
        The configuration's spacing, which the export writes in micrometres;
        its last two entries are the grid's row and column spacing.

    Returns
    -------
    float
        The common row and column spacing.

    Raises
    ------
    ValueError
        If the last two entries are missing, non-finite or non-positive, or
        differ. Mask geometry read on the grid (the interior holes a centre
        line is traced across) needs one pixel size, so a grid whose rows and
        columns are spaced differently is refused rather than reduced to
        either.
    """
    spacing = [float(value) for value in target_spacing][-2:]
    if len(spacing) != 2 or not all(math.isfinite(v) and v > 0.0 for v in spacing):
        raise ValueError(
            f"target_spacing must end in two positive row and column spacings, got "
            f"{list(target_spacing)}"
        )
    if spacing[0] != spacing[1]:
        raise ValueError(
            "the model grid's row and column spacings differ "
            f"({spacing[0]} and {spacing[1]} um); mask geometry on it needs one "
            "pixel size"
        )
    return spacing[0]


def forward_spacings(
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    target_spacing: Sequence[float],
) -> tuple[list[float], list[float]]:
    """The (current, target) spacings nnU-Net's resampler was called with.

    Parameters
    ----------
    properties : mapping
        The case properties; ``properties["spacing"]`` is the read spacing.
    transpose_forward : sequence of int
        The plan's axis permutation.
    target_spacing : sequence of float
        The configuration's spacing.

    Returns
    -------
    current : list of float
        The read spacing permuted by ``transpose_forward`` (as
        ``original_spacing`` in ``run_case_npy``).
    target : list of float
        ``target_spacing``, with the unchanged slice spacing prepended when
        the configuration is 2D (two entries) but the data carries a
        singleton Z, exactly as the preprocessor extends it.
    """
    spacing = [float(value) for value in properties["spacing"]]
    current = [spacing[axis] for axis in transpose_forward]
    target = [float(value) for value in target_spacing]
    if len(target) < len(current):
        target = [current[0]] + target
    return current, target


def resample_case_labels_to_model_geometry(
    labels_yx: np.ndarray,
    *,
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    target_spatial_shape: Sequence[int],
    target_spacing: Sequence[float],
    resampling_fn_seg: Callable[..., np.ndarray],
) -> np.ndarray:
    """Move a native ``(Y, X)`` label map onto nnU-Net's preprocessed case grid.

    Replays ``transpose_forward`` -> crop by ``bbox_used_for_cropping`` ->
    label-safe resample, using the case's own segmentation resampler.

    Parameters
    ----------
    labels_yx : numpy.ndarray
        Native 2-D label map.
    properties : mapping
        The case properties (``spacing``, ``bbox_used_for_cropping``).
    transpose_forward : sequence of int
        The plan's axis permutation.
    target_spatial_shape : sequence of int
        The preprocessed ``data.shape[1:]``, a ``(Z, Y, X)`` triple with
        ``Z == 1`` in the 2D configuration.
    target_spacing : sequence of float
        The configuration's spacing.
    resampling_fn_seg : callable
        Called ``(data_cxyz, new_shape, current_spacing, target_spacing)``
        with ``is_seg`` already bound, as
        ``configuration_manager.resampling_fn_seg``.

    Returns
    -------
    numpy.ndarray
        ``int32`` labels of shape ``target_spatial_shape`` (the leading
        channel axis dropped), aligned with the preprocessed image and
        segmentation; callers take ``[0]`` to reach the ``(Y', X')`` plane.

    Raises
    ------
    ValueError
        If the labels are not 2-D, ``target_spatial_shape`` is not a triple,
        a label is negative on the grouped path, or the grouped path finds a
        resampled pixel with no label of its group next to its sample point.

    Notes
    -----
    A cropped map already of the target shape is returned as it is. nnU-Net's
    default order-1 label resampler is applied one group of mutually distant
    labels at a time, with a result equal pixel for pixel to the
    label-by-label resample (see the module Notes); any other resampler is
    called once on the whole map.
    """
    labels = np.asarray(labels_yx)
    if labels.ndim != 2:
        raise ValueError(f"native instance labels must be 2-D (Y, X), got {labels.shape}")
    target_spatial_shape = tuple(int(value) for value in target_spatial_shape)
    if len(target_spatial_shape) != 3:
        raise ValueError(
            "target_spatial_shape must be the preprocessed (Z, Y, X) triple, got "
            f"{target_spatial_shape}"
        )

    # (Y, X) -> the (Z=1, Y, X) spatial volume nnU-Net reads for a 2D case, then
    # transpose by the plan's transpose_forward exactly as run_case_npy does.
    volume = labels[None]
    volume = np.transpose(volume, tuple(int(axis) for axis in transpose_forward))

    bbox = properties["bbox_used_for_cropping"]
    cropped = volume[spatial_crop_slices(bbox)]

    # A case acquired at the target spacing keeps its cropped shape on the
    # grid, and nnU-Net's segmentation resampler then returns its input
    # unchanged (``resample_data_or_seg`` resamples only when the shapes
    # differ, and the torch resampler likewise returns equal-shape data as it
    # is). The cropped labels are therefore already the labels on the grid, so
    # they are returned as they are rather than passed through the grouped
    # resample, which would rebuild the same map at the cost of a dilation and
    # a whole-field resize per label group.
    if tuple(int(value) for value in cropped.shape) == target_spatial_shape:
        return np.ascontiguousarray(cropped.astype(np.int32))

    current_spacing, resolved_target_spacing = forward_spacings(
        properties, transpose_forward, target_spacing
    )

    def resample(data: np.ndarray) -> np.ndarray:
        return resampling_fn_seg(
            data,
            target_spatial_shape,
            current_spacing,
            resolved_target_spacing,
        )

    if _is_order_one_label_resize(resampling_fn_seg):
        return _resample_labels_in_separated_groups(cropped, target_spatial_shape, resample)
    return np.ascontiguousarray(resample(cropped[None])[0].astype(np.int32))


def _is_order_one_label_resize(resampling_fn_seg: Callable[..., np.ndarray]) -> bool:
    """Whether the resampler is nnU-Net's label-safe bilinear resize.

    That is ``resample_data_or_seg_to_shape`` bound with ``is_seg=True`` and
    ``order=1``, the segmentation resampler nnU-Net plans by default. Only its
    reads are known to stay within a pixel of each sample point; any other
    resampler is called once on the whole label map.
    """

    if not isinstance(resampling_fn_seg, partial):
        return False
    func = resampling_fn_seg.func
    keywords = resampling_fn_seg.keywords
    return (
        getattr(func, "__name__", "") == "resample_data_or_seg_to_shape"
        and getattr(func, "__module__", "").startswith("nnunetv2.preprocessing.resampling")
        and not resampling_fn_seg.args
        and keywords.get("is_seg") is True
        and keywords.get("order") == 1
    )


def _label_groups(volume: np.ndarray) -> list[np.ndarray]:
    """The volume's labels in groups whose members are far apart.

    Greedy: each label, in increasing order, joins the first group none of
    whose labels' bounding boxes comes within ``_GROUP_SEPARATION_PX`` of its
    own on every axis.
    """

    groups: list[list[int]] = []
    group_lows: list[list[np.ndarray]] = []
    group_highs: list[list[np.ndarray]] = []
    for index, box in enumerate(ndimage.find_objects(volume)):
        if box is None:
            continue
        low = np.array([axis.start for axis in box])
        high = np.array([axis.stop - 1 for axis in box])
        for members, lows, highs in zip(groups, group_lows, group_highs, strict=True):
            lows_array = np.asarray(lows)
            highs_array = np.asarray(highs)
            apart = (
                (lows_array - high >= _GROUP_SEPARATION_PX)
                | (low - highs_array >= _GROUP_SEPARATION_PX)
            ).any(axis=1)
            if apart.all():
                members.append(index + 1)
                lows.append(low)
                highs.append(high)
                break
        else:
            groups.append([index + 1])
            group_lows.append([low])
            group_highs.append([high])
    return [np.asarray(members, dtype=volume.dtype) for members in groups]


def _resample_labels_in_separated_groups(
    cropped: np.ndarray,
    target_spatial_shape: tuple[int, ...],
    resample: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """The label-by-label resample, computed one group of distant labels at a time.

    ``resample`` is nnU-Net's order-1 label resampler bound to the target shape
    and spacings. Called on a group's 0/1 indicator it marks the output pixels
    where one of the group's labels reaches one half, with the value it gives
    that label alone, because no other label of the group lies in the pixel's
    reads. Which label it is comes from the group's labels grown by one pixel
    and read at the input pixel nearest each output pixel's sample point. Each
    output pixel keeps the highest label any group gives it, as the
    label-by-label resample, which writes labels in increasing order, does.
    """

    volume = np.ascontiguousarray(np.asarray(cropped).astype(np.int64, copy=False))
    if volume.size and volume.min() < 0:
        raise ValueError("instance labels must be non-negative")
    # The input pixel nearest each output pixel's sample point along each
    # axis, by the pixel-centre convention the resampler samples with.
    nearest = []
    for in_size, out_size in zip(volume.shape, target_spatial_shape, strict=True):
        centres = (np.arange(out_size) + 0.5) * (in_size / out_size) - 0.5
        nearest.append(np.clip(np.rint(centres), 0, in_size - 1).astype(np.intp))
    out = np.zeros(target_spatial_shape, dtype=np.int64)
    for members in _label_groups(volume):
        in_group = np.isin(volume, members)
        reached = np.asarray(resample(in_group.astype(np.int32)[None]))[0] != 0
        if not reached.any():
            continue
        grown = ndimage.grey_dilation(np.where(in_group, volume, 0), size=(3,) * volume.ndim)
        label = grown[np.ix_(*nearest)]
        if np.any(reached & (label == 0)):
            raise ValueError(
                "a resampled label has no label of its group next to its sample point; "
                "the resampler reads farther than one pixel"
            )
        np.maximum(out, np.where(reached, label, 0), out=out)
    return np.ascontiguousarray(out.astype(np.int32))


def map_point_to_model_geometry(
    row_px: float,
    col_px: float,
    *,
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    cropped_spatial_shape: Sequence[int],
    target_spatial_shape: Sequence[int],
) -> tuple[float, float]:
    """Map a native ``(row, col)`` base coordinate onto the preprocessed case grid.

    Parameters
    ----------
    row_px, col_px : float
        Native pixel coordinate.
    properties : mapping
        The case properties (``bbox_used_for_cropping``).
    transpose_forward : sequence of int
        The plan's axis permutation.
    cropped_spatial_shape : sequence of int
        ``shape_after_cropping_and_before_resampling``, a ``(Z, Y, X)``
        triple.
    target_spatial_shape : sequence of int
        The preprocessed ``data.shape[1:]``, a ``(Z, Y, X)`` triple.

    Returns
    -------
    tuple of float
        ``(row', col')`` in the preprocessed ``(Y', X')`` frame.

    Notes
    -----
    The point begins at ``(Z=0, row, col)`` in the native volume, is permuted
    by ``transpose_forward``, shifted by the crop origin (the lower ``bbox``
    bound per axis), and scaled per axis with the pixel-centre convention
    ``(shifted + 0.5) * target / cropped - 0.5``; an axis of zero cropped
    extent is left unscaled. The scale is taken per axis so an anisotropic
    in-plane resample maps correctly.
    """
    transpose_forward = tuple(int(axis) for axis in transpose_forward)
    cropped_spatial_shape = tuple(int(value) for value in cropped_spatial_shape)
    target_spatial_shape = tuple(int(value) for value in target_spatial_shape)

    native_coords = (0.0, float(row_px), float(col_px))
    transposed = [native_coords[axis] for axis in transpose_forward]

    bbox = properties["bbox_used_for_cropping"]
    shifted = [transposed[axis] - float(bbox[axis][0]) for axis in range(3)]

    scaled = []
    for axis in range(3):
        source_extent = cropped_spatial_shape[axis]
        target_extent = target_spatial_shape[axis]
        ratio = (target_extent / source_extent) if source_extent > 0 else 1.0
        scaled.append((shifted[axis] + 0.5) * ratio - 0.5)

    # In the preprocessed (Z, Y, X) frame the in-plane coordinate is (Y', X').
    return scaled[1], scaled[2]


def map_model_pixel_to_native(
    row: float,
    col: float,
    *,
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    cropped_spatial_shape: Sequence[int],
    target_spatial_shape: Sequence[int],
    native_spatial_shape: Sequence[int] | None = None,
) -> tuple[float, float]:
    """Map a pixel of the preprocessed ``(Y', X')`` grid back to native ``(row, col)``.

    Parameters
    ----------
    row, col : float
        Grid pixel.
    properties, transpose_forward, cropped_spatial_shape, target_spatial_shape
        As :func:`map_point_to_model_geometry`.
    native_spatial_shape : sequence of int or None
        Native ``(Y, X)``; when given, the result is clamped to
        ``[0, extent - 1]`` per axis.

    Returns
    -------
    tuple of float
        Native ``(row, col)`` in pixel units. It need not be an integer: a
        grid pixel on a coarser or finer grid falls between native pixels.

    Raises
    ------
    ValueError
        If ``transpose_forward`` is not a permutation of ``(0, 1, 2)``.

    Notes
    -----
    Undoes the resample with the resampler's pixel-centre convention (grid
    pixel ``g`` sampled input coordinate ``(g + 0.5) * cropped / target -
    0.5``), adds back the crop origin, and undoes ``transpose_forward``, the
    exact inverse of :func:`map_point_to_model_geometry` before clamping.

    On an upsampled grid the first and last grid pixels sample just outside
    the centres of the native edge pixels (grid pixel 0 maps to a small
    negative coordinate). The clamp is sound because such a point still lies
    within the edge pixel's own footprint, and a coordinate off the image is
    not a place a point can be recorded.
    """
    transpose_forward = tuple(int(axis) for axis in transpose_forward)
    if sorted(transpose_forward) != [0, 1, 2]:
        raise ValueError(f"transpose_forward must permute (0, 1, 2), got {transpose_forward}")
    cropped_spatial_shape = tuple(int(value) for value in cropped_spatial_shape)
    target_spatial_shape = tuple(int(value) for value in target_spatial_shape)
    bbox = properties["bbox_used_for_cropping"]

    grid = (0.0, float(row), float(col))
    in_transposed_frame = []
    for axis in range(3):
        source_extent = cropped_spatial_shape[axis]
        target_extent = target_spatial_shape[axis]
        scale = (source_extent / target_extent) if target_extent > 0 else 1.0
        cropped_coordinate = (grid[axis] + 0.5) * scale - 0.5
        in_transposed_frame.append(cropped_coordinate + float(bbox[axis][0]))

    native = [0.0, 0.0, 0.0]
    for axis, source_axis in enumerate(transpose_forward):
        native[source_axis] = in_transposed_frame[axis]
    row_out, col_out = native[1], native[2]
    if native_spatial_shape is not None:
        height, width = (int(value) for value in native_spatial_shape)
        row_out = min(max(row_out, 0.0), float(height - 1))
        col_out = min(max(col_out, 0.0), float(width - 1))
    return row_out, col_out


@dataclass(frozen=True)
class ModelCaseGeometry:
    """One case's native-to-grid geometry, as nnU-Net's preprocessor recorded it.

    Attributes
    ----------
    properties : mapping
        The mapping ``run_case`` returned for the case (spacing,
        ``bbox_used_for_cropping``,
        ``shape_after_cropping_and_before_resampling``).
    transpose_forward : tuple of int
        From the plan the case was preprocessed under.
    target_spatial_shape : tuple of int
        The preprocessed ``data.shape[1:]``.
    target_spacing : tuple of float
        From the configuration the case was preprocessed under.
    resampling_fn_seg : callable
        The configuration's segmentation resampler.
    """

    properties: Mapping[str, object]
    transpose_forward: tuple[int, ...]
    target_spatial_shape: tuple[int, int, int]
    target_spacing: tuple[float, ...]
    resampling_fn_seg: Callable[..., np.ndarray]

    @property
    def pixel_size_um(self) -> float:
        """The grid's in-plane pixel size (:func:`model_grid_pixel_size_um`)."""

        return model_grid_pixel_size_um(self.target_spacing)

    @property
    def cropped_spatial_shape(self) -> tuple[int, ...]:
        """The case's ``shape_after_cropping_and_before_resampling``."""
        return tuple(
            int(value)
            for value in self.properties["shape_after_cropping_and_before_resampling"]
        )

    def labels_to_grid(self, labels_yx: np.ndarray) -> np.ndarray:
        """A native ``(Y, X)`` label map on the ``(Y', X')`` grid.

        :func:`resample_case_labels_to_model_geometry` for this case, plane 0.
        """

        return resample_case_labels_to_model_geometry(
            labels_yx,
            properties=self.properties,
            transpose_forward=self.transpose_forward,
            target_spatial_shape=self.target_spatial_shape,
            target_spacing=self.target_spacing,
            resampling_fn_seg=self.resampling_fn_seg,
        )[0]

    def grid_pixel_to_native(
        self,
        row: float,
        col: float,
        *,
        native_spatial_shape: Sequence[int] | None = None,
    ) -> tuple[float, float]:
        """A ``(Y', X')`` grid pixel as a native ``(row, col)`` coordinate.

        :func:`map_model_pixel_to_native` for this case, clamped to the
        native image when its ``(Y, X)`` shape is given.
        """

        return map_model_pixel_to_native(
            row,
            col,
            properties=self.properties,
            transpose_forward=self.transpose_forward,
            cropped_spatial_shape=self.cropped_spatial_shape,
            target_spatial_shape=self.target_spatial_shape,
            native_spatial_shape=native_spatial_shape,
        )


__all__ = [
    "ModelCaseGeometry",
    "forward_spacings",
    "map_model_pixel_to_native",
    "map_point_to_model_geometry",
    "model_grid_pixel_size_um",
    "resample_case_labels_to_model_geometry",
    "spatial_crop_slices",
]
