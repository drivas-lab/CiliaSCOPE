"""Seg-only dataloader with dihedral-only spatial augmentation.

The loader keeps the stock nnU-Net sampling and foreground oversampling but
replaces nnU-Net's augmentation pipeline: each sampled case takes a single
random transform from ``DIHEDRAL_TRANSFORMS`` (the dihedral group D4, axis-aligned
flips and quarter turns), and the only further augmentation is the transform
pipeline passed as ``transforms``, applied to the image alone (the trainers pass
nnU-Net's photometric steps restricted to fluorescence channels). There is no
continuous ``SpatialTransform``. A segmentation-only model trained through this
loader matches the spatial augmentation of the multi-head loader
(:mod:`ciliascope.training.nnunet.loaders.aux_heads`, a subclass) when the
latter's continuous rotation and scaling are off, so a comparison of core
segmentation between the two is not confounded by augmentation strength.

The patch a sample yields is defined in the *transformed* frame: the whole case
is transformed, the foreground locations nnU-Net oversamples toward are taken
from the transformed segmentation, and the bounding box is drawn over the
transformed shape. Transforming first and cropping second is what keeps a
non-square patch the same shape under a quarter turn. The loader produces that
patch without transforming the whole case. A flip or quarter turn sends an
axis-aligned box to an axis-aligned box, so the transformed-frame box is mapped
back to the box of source pixels it covers, that box alone is read (the
preprocessed arrays are opened lazily and slicing reads only the chunks it
touches), padded with zero where it runs past the field, and transformed. The
foreground coordinates are computed once per case in the field's own frame and
mapped through the transform into the row-major order ``np.argwhere`` gives
over the transformed segmentation, because ``get_bbox`` picks one of them by a
random index and the order decides which. The patch and the random draws are
therefore identical to transforming the whole case and cropping it, at the cost
of reading one patch.

Deep-supervision downsampling reuses nnU-Net's own segmentation transform, so
the segmentation targets are identical to the stock trainer's up to the spatial
augmentation.
"""

from __future__ import annotations

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import (
    DownsampleSegForDSTransform,
)

from ciliascope.training.nnunet.trainers.seeded_base import (
    draw_generator_seed,
    nnUNetDataLoaderSeeded,
)

from ciliascope.training.objectives.aux_target_derivation import DIHEDRAL_TRANSFORMS

#: Transforms that exchange the in-plane axes.
_AXIS_SWAPPING = frozenset({"rot90", "rot270", "transpose", "antitranspose"})


def apply_dihedral_inplane(array: np.ndarray, transform: str) -> np.ndarray:
    """Apply a dihedral transform to the last two (in-plane Y, X) axes of an array.

    Parameters
    ----------
    array : np.ndarray
        Any array with at least two axes; leading axes are carried along.
    transform : str
        One of ``DIHEDRAL_TRANSFORMS``: ``identity``, ``hflip`` (reverse X),
        ``vflip`` (reverse Y), ``rot90``, ``rot180``, ``rot270``,
        ``transpose`` (swap Y and X) or ``antitranspose`` (swap, then reverse
        both).

    Returns
    -------
    np.ndarray
        A C-contiguous array; the axis-swapping transforms exchange the last
        two dimensions.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.

    Notes
    -----
    The convention matches ``ciliascope.training.objectives.dihedral.apply_dihedral_2d``
    (rot90 is a counter-clockwise quarter turn), so an image transformed here and a
    mask transformed by the auxiliary target re-derivation move together.
    """
    if transform == "identity":
        result = array
    elif transform == "hflip":
        result = np.flip(array, axis=-1)
    elif transform == "vflip":
        result = np.flip(array, axis=-2)
    elif transform == "rot90":
        result = np.rot90(array, k=1, axes=(-2, -1))
    elif transform == "rot180":
        result = np.rot90(array, k=2, axes=(-2, -1))
    elif transform == "rot270":
        result = np.rot90(array, k=3, axes=(-2, -1))
    elif transform == "transpose":
        result = np.swapaxes(array, -2, -1)
    elif transform == "antitranspose":
        result = np.flip(np.swapaxes(array, -2, -1), axis=(-2, -1))
    else:
        raise ValueError(f"unknown dihedral transform {transform!r}; expected {DIHEDRAL_TRANSFORMS}")
    return np.ascontiguousarray(result)


def dihedral_inplane_shape(height: int, width: int, transform: str) -> tuple[int, int]:
    """Find the shape of a plane after a dihedral transformation.

    Parameters
    ----------
    height : int
        Number of input rows.
    width : int
        Number of input columns.
    transform : str
        One of ``DIHEDRAL_TRANSFORMS``.

    Returns
    -------
    tuple[int, int]
        Output height and width in pixels, reversed for axis-swapping transforms.

    Raises
    ------
    ValueError
        If ``transform`` is not one of ``DIHEDRAL_TRANSFORMS``.
    """
    if transform not in DIHEDRAL_TRANSFORMS:
        raise ValueError(f"unknown dihedral transform {transform!r}; expected {DIHEDRAL_TRANSFORMS}")
    if transform in _AXIS_SWAPPING:
        return int(width), int(height)
    return int(height), int(width)


def map_pixels_dihedral(
    rows: np.ndarray, cols: np.ndarray, transform: str, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Where integer pixels ``(rows, cols)`` of an ``(height, width)`` plane land.

    The pixel-index form of ``ciliascope.training.objectives.dihedral.transform_point``:
    pixel ``(r, c)`` of the source plane holds the value that
    :func:`apply_dihedral_inplane` puts at the returned ``(r', c')``.

    Parameters
    ----------
    rows, cols : np.ndarray
        Integer pixel indices in the source plane.
    transform : str
        One of ``DIHEDRAL_TRANSFORMS``.
    height, width : int
        Shape of the source plane.

    Returns
    -------
    tuple of np.ndarray
        ``(rows', cols')`` in the transformed plane.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    if transform == "identity":
        return rows, cols
    if transform == "hflip":
        return rows, (width - 1) - cols
    if transform == "vflip":
        return (height - 1) - rows, cols
    if transform == "rot90":
        return (width - 1) - cols, rows
    if transform == "rot180":
        return (height - 1) - rows, (width - 1) - cols
    if transform == "rot270":
        return cols, (height - 1) - rows
    if transform == "transpose":
        return cols, rows
    if transform == "antitranspose":
        return (width - 1) - cols, (height - 1) - rows
    raise ValueError(f"unknown dihedral transform {transform!r}; expected {DIHEDRAL_TRANSFORMS}")


def source_box_of_transformed_box(
    rows: tuple[int, int],
    cols: tuple[int, int],
    transform: str,
    height: int,
    width: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """The source-frame box whose pixels a transformed-frame box covers.

    Parameters
    ----------
    rows, cols : tuple of (int, int)
        Half-open ``[lower, upper)`` ranges in the frame of the transformed
        plane; they may run past its edges on any side.
    transform : str
        One of ``DIHEDRAL_TRANSFORMS``.
    height, width : int
        Shape of the source (untransformed) plane.

    Returns
    -------
    tuple of (tuple of (int, int), tuple of (int, int))
        The half-open ``(rows, cols)`` ranges of the source plane that the
        transform carries onto that box, with out-of-field positions carried to
        out-of-field positions, so that cropping the returned box (padding as
        needed) and applying ``transform`` to the crop equals cropping the
        transformed plane to the given box.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    (y0, y1), (x0, x1) = (int(rows[0]), int(rows[1])), (int(cols[0]), int(cols[1]))
    h, w = int(height), int(width)
    if transform == "identity":
        return (y0, y1), (x0, x1)
    if transform == "hflip":
        return (y0, y1), (w - x1, w - x0)
    if transform == "vflip":
        return (h - y1, h - y0), (x0, x1)
    if transform == "rot90":
        return (x0, x1), (w - y1, w - y0)
    if transform == "rot180":
        return (h - y1, h - y0), (w - x1, w - x0)
    if transform == "rot270":
        return (h - x1, h - x0), (y0, y1)
    if transform == "transpose":
        return (x0, x1), (y0, y1)
    if transform == "antitranspose":
        return (h - x1, h - x0), (w - y1, w - y0)
    raise ValueError(f"unknown dihedral transform {transform!r}; expected {DIHEDRAL_TRANSFORMS}")


def transformed_voxel_locations(
    flat_indices: np.ndarray,
    spatial_shape: tuple[int, int, int],
    transform: str,
) -> np.ndarray:
    """``np.argwhere`` rows for a set of voxels, taken in the transformed frame.

    Parameters
    ----------
    flat_indices : np.ndarray
        Row-major indices into a ``(Z, Y, X)`` volume of ``spatial_shape``.
    spatial_shape : tuple of (int, int, int)
        The untransformed volume's ``(Z, Y, X)`` shape.
    transform : str
        One of ``DIHEDRAL_TRANSFORMS``.

    Returns
    -------
    np.ndarray
        The ``(N, 4)`` ``intp`` array ``np.argwhere`` would give for those
        voxels over the transformed ``(1, Z, Y', X')`` segmentation: a leading
        zero channel column, then ``(z, y', x')``, in the transformed frame's
        row-major order.
    """
    depth, height, width = (int(v) for v in spatial_shape)
    flat = np.asarray(flat_indices, dtype=np.intp)
    z, plane = np.divmod(flat, height * width)
    rows, cols = np.divmod(plane, width)
    rows_t, cols_t = map_pixels_dihedral(rows, cols, transform, height, width)
    if transform != "identity":
        order = np.lexsort((cols_t, rows_t, z))
        z, rows_t, cols_t = z[order], rows_t[order], cols_t[order]
    locations = np.zeros((flat.size, 4), dtype=np.intp)
    locations[:, 1] = z
    locations[:, 2] = rows_t
    locations[:, 3] = cols_t
    return locations


#: The value nnU-Net's preprocessing writes into the segmentation over background
#: pixels that lie outside the image's nonzero mask (``crop_to_nonzero``'s
#: ``nonzero_label``). It is not the ignore label, which is a positive value.
CROP_TO_NONZERO_MARKER = -1


def background_fill_crop_marker(seg: np.ndarray) -> np.ndarray:
    """Map nnU-Net's crop-to-nonzero marker to background, as the stock pipeline does.

    Parameters
    ----------
    seg : np.ndarray
        A segmentation crop as nnU-Net's preprocessing stored it.

    Returns
    -------
    np.ndarray
        A new array of the input's dtype with every ``-1`` replaced by ``0``;
        the input is not modified.

    Notes
    -----
    ``crop_to_nonzero`` builds a nonzero mask from the image (all channels zero ->
    outside, then ``binary_fill_holes``) and overwrites the stored segmentation with
    ``-1`` where a pixel is background *and* outside that mask; labelled pixels keep
    their label. For the 2D export, whose cases carry a singleton Z axis, the hole
    fill is a no-op, so every all-channel-zero background pixel becomes ``-1``.

    The stock training and validation transform pipelines undo that with
    ``RemoveLabelTansform(-1, 0)`` before the loss sees the target; the dihedral
    loaders bypass those pipelines, so they apply the same remap here. This dataset
    carries no ignore label, so a ``-1`` reaching the two-class Dice+CE is an
    out-of-range class index and the CUDA kernels assert. Fields with all-channel-zero
    pixels are common in the corpus (8-bit quantization sends the darkest pixels to
    zero), so the remap is on the ordinary path, not an edge case.
    """
    return np.where(seg == CROP_TO_NONZERO_MARKER, 0, seg).astype(seg.dtype, copy=False)


class nnUNetDataLoaderDihedral(nnUNetDataLoaderSeeded):
    """Seg-only loader applying one random dihedral transform per sampled case.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetDataLoaderSeeded`
    and takes its positional and keyword arguments, plus:

    Parameters
    ----------
    deep_supervision_scales : optional
        Builds nnU-Net's own segmentation downsampling so the target pyramid
        matches the base trainer; ``None`` yields a single full-resolution
        target.
    dihedral_augment : bool, optional
        ``False`` (the validation loader) forces the identity transform so
        validation patches are un-augmented.
    dihedral_seed : int or None, optional
        Seed of the transform generator; ``None`` draws one from NumPy's global
        stream. Each augmentation worker reseeds the generator as it starts.

    Raises
    ------
    RuntimeError
        When drawing a batch, if a case carries a segmentation from a previous
        cascade stage or a segmentation with more than one channel.
    """

    def __init__(
        self,
        *args,
        deep_supervision_scales=None,
        dihedral_augment: bool = True,
        dihedral_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        # The base loader consumes label_manager to derive annotated_classes_key and
        # has_ignore but does not keep it; the foreground locations need its
        # foreground_labels, so capture it from the constructor arguments (it is
        # the fifth positional, matching the base signature).
        self.label_manager = args[4] if len(args) > 4 else kwargs["label_manager"]
        self.dihedral_augment = bool(dihedral_augment)
        # Without an explicit seed the generator is seeded from NumPy's global
        # stream, which a seeded training run has seeded before building its
        # loaders.
        self._dihedral_rng = np.random.RandomState(
            draw_generator_seed() if dihedral_seed is None else dihedral_seed
        )
        self._ds_transform = (
            DownsampleSegForDSTransform(deep_supervision_scales)
            if deep_supervision_scales is not None
            else None
        )
        # Per case, the row-major flat indices of each foreground label's voxels in
        # the field's own frame. A few tens of thousands of indices per case; the
        # segmentation is read whole once per case and loader, not once per draw.
        self._foreground_flat: dict[str, dict] = {}
        # Per-worker cache of lazily opened dataset handles (blosc2/mmap + metadata)
        # so repeated patch draws do not re-open files and re-unpickle metadata on
        # network filesystems every sample.
        self._case_cache: dict[str, tuple] = {}

    def __getstate__(self):
        # Augmentation workers receive the loader by pickling; each builds its own
        # per-case caches rather than receiving the parent's.
        state = self.__dict__.copy()
        state["_foreground_flat"] = {}
        state["_case_cache"] = {}
        return state

    def _load_case_cached(self, case_id):
        cached = self._case_cache.get(case_id)
        if cached is None:
            cached = self._data.load_case(case_id)
            self._case_cache[case_id] = cached
        return cached

    def set_thread_id(self, thread_id):
        """Reseed the worker as the base does, then give it its own dihedral generator."""
        # The generator is built in the trainer process, and every augmentation
        # worker receives a copy of it in the same state. Reseeding it from the
        # worker's global stream, which the base loader has just seeded, gives
        # each worker its own dihedral sequence.
        super().set_thread_id(thread_id)
        self._dihedral_rng = np.random.RandomState(draw_generator_seed())

    def _pick_transform(self) -> str:
        if not self.dihedral_augment:
            return "identity"
        return str(DIHEDRAL_TRANSFORMS[self._dihedral_rng.randint(len(DIHEDRAL_TRANSFORMS))])

    def _downsample_seg(self, seg_tensor: torch.Tensor):
        """Return the seg target: a DS pyramid list, or the single tensor if no DS."""
        if self._ds_transform is None:
            return seg_tensor
        return self._ds_transform(segmentation=seg_tensor)["segmentation"]

    def _class_locations(self, case_id, seg, spatial_shape, transform: str) -> dict:
        """``get_bbox``'s foreground locations for the transformed case.

        Each value equals ``np.argwhere`` over the transformed, marker-filled
        ``(1, Z, Y', X')`` segmentation, in contents and order, keyed as nnU-Net's
        preprocessing keys ``properties['class_locations']`` (whose stored lists
        are subsampled and so are not used).
        """
        flat_by_label = self._foreground_flat.get(case_id)
        seg_volume = None
        if flat_by_label is None:
            seg_volume = self._seg_volume(seg)
            flat_by_label = {
                label: np.flatnonzero(seg_volume == label).astype(np.intp)
                for label in self.label_manager.foreground_labels
            }
            self._foreground_flat[case_id] = flat_by_label
        class_locations = {
            label: transformed_voxel_locations(flat, spatial_shape, transform)
            for label, flat in flat_by_label.items()
        }
        if self.has_ignore:
            # Uniform sampling over all annotated voxels, keyed by the
            # annotated-classes tuple, mirrors nnU-Net's ignore-label handling:
            # preprocessing collects ``np.isin(seg, [-1] + all_labels)``, i.e.
            # everything except the ignore label (a positive value). That set is
            # most of the field, so it is recomputed per draw rather than cached.
            if seg_volume is None:
                seg_volume = self._seg_volume(seg)
            annotated = np.flatnonzero(np.isin(seg_volume, self.annotated_classes_key))
            class_locations[self.annotated_classes_key] = transformed_voxel_locations(
                annotated, spatial_shape, transform
            )
        return class_locations

    @staticmethod
    def _seg_volume(seg) -> np.ndarray:
        volume = np.asarray(seg[:])
        if volume.shape[0] != 1:
            raise RuntimeError(
                f"the dihedral dataloader expects a one-channel segmentation, got {volume.shape}"
            )
        return volume[0]

    def _sample_patch_box(self, j: int, case_id):
        """Draw one sample's case, transform and patch box, in the stock draw order.

        Returns ``(data, seg, properties, transform, spatial_shape, bbox,
        source_bbox)``: the lazily opened case arrays, the dihedral transform, the
        case's ``(Z, Y, X)`` shape, the patch box in the transformed frame (as
        ``get_bbox`` drew it), and the box of source pixels it covers.
        """
        force_fg = self.get_do_oversample(j)
        data, seg, seg_prev, properties = self._load_case_cached(case_id)
        if seg_prev is not None:
            raise RuntimeError(
                "the dihedral dataloader does not support the cascade (seg_prev)"
            )
        transform = self._pick_transform()
        spatial_shape = tuple(int(v) for v in data.shape[1:])
        depth, height, width = spatial_shape
        shape_t = (depth, *dihedral_inplane_shape(height, width, transform))
        # get_bbox reads the locations only to force foreground or to sample the
        # annotated voxels of an ignore-label dataset.
        class_locations = (
            self._class_locations(case_id, seg, spatial_shape, transform)
            if force_fg or self.has_ignore
            else None
        )
        bbox_lbs, bbox_ubs = self.get_bbox(shape_t, force_fg, class_locations)
        bbox = [[lb, ub] for lb, ub in zip(bbox_lbs, bbox_ubs)]
        rows, cols = source_box_of_transformed_box(
            (bbox[-2][0], bbox[-2][1]), (bbox[-1][0], bbox[-1][1]), transform, height, width
        )
        source_bbox = [[int(bbox[0][0]), int(bbox[0][1])], list(rows), list(cols)]
        return data, seg, properties, transform, spatial_shape, bbox, source_bbox

    def _crop_image(self, case_id, data, source_bbox) -> np.ndarray:
        """The source-frame crop of the input planes, zero past the field."""
        return crop_and_pad_nd(data, source_bbox, 0)

    def _image_and_seg_patch(self, case_id, data, seg, transform, source_bbox):
        """The transformed image and segmentation patches as tensors.

        The segmentation is padded past the field with background (0), not the crop
        marker (-1): this dataset carries no ignore label, so DC_and_CE feeds the CE
        target directly and a -1 asserts. The crop is exactly the network patch (no
        larger initial patch whose margin nnU-Net would center-crop the -1 out of),
        so out-of-field pixels are supervised as background, matching the
        zero-padded image.
        """
        image = apply_dihedral_inplane(self._crop_image(case_id, data, source_bbox), transform)
        seg_patch = apply_dihedral_inplane(
            background_fill_crop_marker(
                crop_and_pad_nd(seg, source_bbox, 0, cast_cropped_to=np.int16)
            ),
            transform,
        )
        data_cropped = torch.from_numpy(image).float()
        seg_cropped = torch.from_numpy(seg_patch).to(torch.int16)
        if self.patch_size_was_2d:
            data_cropped = data_cropped[:, 0]
            seg_cropped = seg_cropped[:, 0]
        if self.transforms is not None:
            data_cropped = self.transforms(image=data_cropped)["image"]
        return data_cropped, seg_cropped

    def _store_sample(self, j: int, data_cropped, seg_cropped, data_all, seg_all):
        seg_sample = self._downsample_seg(seg_cropped)
        if data_all is None:
            data_all = torch.empty((self.batch_size, *data_cropped.shape), dtype=torch.float32)
        data_all[j] = data_cropped
        if isinstance(seg_sample, list):
            if seg_all is None:
                seg_all = [
                    torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in seg_sample
                ]
            for s_idx, s in enumerate(seg_sample):
                seg_all[s_idx][j] = s
        else:
            if seg_all is None:
                seg_all = torch.empty((self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
            seg_all[j] = seg_sample
        return data_all, seg_all

    def generate_train_batch(self):
        """Return ``{"data", "target", "keys"}`` with dihedrally transformed patches."""
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    data, seg, _properties, transform, _shape, _bbox, source_bbox = (
                        self._sample_patch_box(j, i)
                    )
                    data_cropped, seg_cropped = self._image_and_seg_patch(
                        i, data, seg, transform, source_bbox
                    )
                    data_all, seg_all = self._store_sample(
                        j, data_cropped, seg_cropped, data_all, seg_all
                    )

        return {"data": data_all, "target": seg_all, "keys": selected_keys}
