"""Multi-head dataloader: dihedral and affine augmentation with in-frame target re-derivation.

The head targets -- the endpoint-side base label and the nucleus signed-distance
field -- are derived from *instance* masks, and nnU-Net resamples every case to a
common target spacing. So the instance masks are first moved onto the case's
preprocessed grid (once per run, by the trainer, into the store of
:mod:`ciliascope.training.nnunet.aux_source_store`), then each sample takes one
random dihedral transform, optionally a continuous rotation and scaling, a patch
of the transformed case, and the base evidence points carried into that patch's
frame, and only then are the targets re-derived from the transformed, cropped
masks (``rederive_aux_targets``). Re-deriving after the transform keeps each base
point paired with the endpoint of its own cilium in the augmented frame; a
mismatch there is the property a silent bug would break while still training and
scoring cleanly.

Without the continuous transform, the patch is the one the whole case,
transformed and then cropped, would give (so a rotation that swaps the in-plane
axes cannot change the patch shape and break batch stacking on a non-square
patch); the instance maps go through the same source-box crop and patch transform
as the image
(:class:`~ciliascope.training.nnunet.loaders.dihedral.nnUNetDataLoaderDihedral`
explains why that equals transforming first). The base points are mapped through
the transform over the whole map and then shifted into the patch. With it, an
enclosing source box is cropped, transformed dihedrally, and warped to the patch:
bilinearly for the image, by nearest neighbour for the segmentation and instance
maps; base points follow the same affine map, and the pixel size passed to the
target derivation is divided by the scale. Cilia cut by the patch edge are
excluded from the base-head targets in both paths. The segmentation target fed to
nnU-Net's deep-supervised Dice+CE is nnU-Net's own preprocessed label, cropped and
transformed identically, so the core segmentation is the same quantity a
segmentation-only model learns. The alignment criterion for the resampled
instance footprint and this label is an intersection over union of at least 0.9.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from ciliascope.data.padded_crop import crop_plane_padded
from ciliascope.training.nnunet.aux_source_store import (
    AuxSourceRecord,
    open_aux_cilium_map,
    open_aux_source_maps,
    read_aux_source_record,
)
from ciliascope.training.nnunet.loaders.dihedral import (
    apply_dihedral_inplane,
    background_fill_crop_marker,
    nnUNetDataLoaderDihedral,
    source_box_of_transformed_box,
)
from ciliascope.training.nnunet.trainers.seeded_base import draw_generator_seed
from ciliascope.training.objectives.aux_target_derivation import (
    rederive_aux_targets,
    transform_base_points,
)
from ciliascope.training.objectives.base_orientation_target import (
    ENDPOINT_OFF_LABEL,
    BaseEvidencePoint,
)
from ciliascope.training.objectives.skeleton_recall import (
    DownsampleSkelForDSTransform,
    SkeletonTransform,
)
from ciliascope.training.objectives.spatial_affine import (
    DEFAULT_P_ROTATION,
    DEFAULT_P_SCALING,
    DEFAULT_ROTATION_RANGE_RAD,
    DEFAULT_SCALE_RANGE,
    AffineWarpSpec,
    build_nearest_sample_indices,
    enclosing_source_box,
    forward_matrix_2x3,
    sample_spatial_affine_params,
    truncated_cilium_ids_from_padded_patch,
    warp_base_points_affine,
    warp_image_bilinear,
    warp_label_map_nearest,
)

#: The auxiliary target keys collected per sample: the arrays the batch carries
#: into the compound loss, and the target builder's skip reason per cilium, from
#: which the batch counts the cilia left out because a traced end is off the label.
AUX_BATCH_KEYS: tuple[str, ...] = (
    "base_endpoint_candidates",
    "base_endpoint_target",
    "base_endpoint_valid",
    "cilium_instances",
    "nucleus_distance",
    "nucleus_distance_valid",
    "base_endpoint_skipped",
)


def _shift_points_into_patch(base_points, lb_row, lb_col, patch_h, patch_w):
    """Move base points into the patch frame, dropping any outside it."""
    shifted: list[BaseEvidencePoint] = []
    for point in base_points:
        crop_row = point.row_px - lb_row
        crop_col = point.col_px - lb_col
        if 0.0 <= crop_row <= patch_h - 1 and 0.0 <= crop_col <= patch_w - 1:
            shifted.append(
                BaseEvidencePoint(
                    cilium_id=point.cilium_id,
                    row_px=crop_row,
                    col_px=crop_col,
                    source=point.source,
                )
            )
    return shifted


class nnUNetDataLoaderAuxHeads(nnUNetDataLoaderDihedral):
    """Emit ``data``, the nnU-Net seg target, and the re-derived auxiliary targets.

    Extends :class:`~ciliascope.training.nnunet.loaders.dihedral.nnUNetDataLoaderDihedral`
    and takes its arguments, plus:

    Parameters
    ----------
    aux_source_entries
        Maps each case id to the store entry the trainer resolved for this run
        before building its loaders
        (:func:`~ciliascope.training.nnunet.aux_source_store.ensure_aux_source_store`):
        the case's instance maps on its preprocessed grid, read a patch at a
        time, and its base points and grid pixel size, read once per case and
        loader. The mapping travels with the loader into each augmentation
        worker, so every worker reads the entries the run resolved.
    compute_nucleus_distance : bool, optional
        Derive the nucleus signed-distance target; when false the nucleus map
        is not read.
    spatial_augment : bool, optional
        Apply a continuous rotation and scaling after the dihedral transform
        (2D patches only).
    p_rotation, rotation_range_rad, p_scaling, scale_range : optional
        Parameters of that transform; the defaults are the
        ``ciliascope.training.objectives.spatial_affine`` defaults.
    spatial_seed : int or None, optional
        Seed of the affine generator; ``None`` draws one from NumPy's global
        stream. Each augmentation worker reseeds it as it starts.
    compute_skeleton : bool, optional
        Add a ``"skel"`` target: the bare 1-px skeleton, max-pooled for deep
        supervision (the target of ``nnUNetTrainerCenterlineRecall``).

    Raises
    ------
    FileNotFoundError
        When drawing a batch, if a case has no store entry.
    RuntimeError
        When drawing a batch, if a case's stored sources lie on a different grid
        from its preprocessed data, or the continuous transform meets a 3D
        patch.
    """

    def __init__(
        self,
        *args,
        aux_source_entries,
        deep_supervision_scales=None,
        dihedral_augment: bool = True,
        dihedral_seed: int | None = None,
        compute_nucleus_distance: bool = True,
        spatial_augment: bool = False,
        p_rotation: float = DEFAULT_P_ROTATION,
        rotation_range_rad: tuple[float, float] = DEFAULT_ROTATION_RANGE_RAD,
        p_scaling: float = DEFAULT_P_SCALING,
        scale_range: tuple[float, float] = DEFAULT_SCALE_RANGE,
        spatial_seed: int | None = None,
        compute_skeleton: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            deep_supervision_scales=deep_supervision_scales,
            dihedral_augment=dihedral_augment,
            dihedral_seed=dihedral_seed,
            **kwargs,
        )
        self._aux_source_entries = {
            str(case_id): Path(entry) for case_id, entry in aux_source_entries.items()
        }
        self._compute_nucleus_distance = bool(compute_nucleus_distance)
        self.spatial_augment = bool(spatial_augment)
        self._p_rotation = float(p_rotation)
        self._rotation_range_rad = (float(rotation_range_rad[0]), float(rotation_range_rad[1]))
        self._p_scaling = float(p_scaling)
        self._scale_range = (float(scale_range[0]), float(scale_range[1]))
        self._spatial_rng = (
            np.random.default_rng(
                draw_generator_seed() if spatial_seed is None else spatial_seed
            )
            if self.spatial_augment
            else None
        )
        self._compute_skeleton = bool(compute_skeleton)
        # The centreline target of nnUNetTrainerCenterlineRecall: the bare 1-px
        # skeleton, max-pooled for deep supervision.
        self._skel_transform = SkeletonTransform(do_tube=False) if self._compute_skeleton else None
        self._skel_ds_transform = (
            DownsampleSkelForDSTransform(deep_supervision_scales, pooling="max")
            if self._compute_skeleton and deep_supervision_scales is not None
            else None
        )
        self._aux_records: dict[str, AuxSourceRecord] = {}
        self._aux_maps: dict[str, tuple] = {}

    def __getstate__(self):
        state = super().__getstate__()
        state["_aux_maps"] = {}
        return state

    def set_thread_id(self, thread_id):
        """Reseed the worker as the parent does, then give it its own affine generator."""
        super().set_thread_id(thread_id)
        if self.spatial_augment:
            # Keep PyTorch CPU grid_sample single-threaded per DA worker to avoid
            # OpenMP thread oversubscription on small-CPU GPU slices.
            torch.set_num_threads(1)
            self._spatial_rng = np.random.default_rng(draw_generator_seed())

    def _sample_spatial_affine(self) -> tuple[float, float]:
        if not self.spatial_augment:
            return 0.0, 1.0
        assert self._spatial_rng is not None
        return sample_spatial_affine_params(
            self._spatial_rng,
            p_rotation=self._p_rotation,
            rotation_range_rad=self._rotation_range_rad,
            p_scaling=self._p_scaling,
            scale_range=self._scale_range,
        )

    def _compute_skeleton_target(self, seg_cropped: torch.Tensor):
        assert self._skel_transform is not None
        skel = self._skel_transform(segmentation=seg_cropped)["skel"]
        if self._skel_ds_transform is not None:
            return self._skel_ds_transform(skel=skel)["skel"]
        return skel

    def _store_skeleton(self, j: int, skel_sample, skel_all):
        if isinstance(skel_sample, list):
            if skel_all is None:
                skel_all = [
                    torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in skel_sample
                ]
            for s_idx, s in enumerate(skel_sample):
                skel_all[s_idx][j] = s
        else:
            if skel_all is None:
                skel_all = torch.empty(
                    (self.batch_size, *skel_sample.shape), dtype=skel_sample.dtype
                )
            skel_all[j] = skel_sample
        return skel_all

    def _aux_entry(self, case_id) -> Path:
        entry = self._aux_source_entries.get(str(case_id))
        if entry is None:
            raise FileNotFoundError(
                f"no auxiliary-source entry for case {case_id!r} among the "
                f"{len(self._aux_source_entries)} the trainer resolved for this run; "
                "the trainer writes the store before building its loaders"
            )
        return entry

    def _aux_record(self, case_id) -> AuxSourceRecord:
        record = self._aux_records.get(case_id)
        if record is None:
            record = read_aux_source_record(self._aux_entry(case_id))
            self._aux_records[case_id] = record
        return record

    def _aux_instance_maps(self, case_id):
        maps = self._aux_maps.get(case_id)
        if maps is None:
            if self._compute_nucleus_distance:
                maps = open_aux_source_maps(self._aux_entry(case_id))
            else:
                maps = (open_aux_cilium_map(self._aux_entry(case_id)), None)
            self._aux_maps[case_id] = maps
        return maps

    def generate_train_batch(self):
        """Return ``{"data", "target", "aux", "keys"}``, plus ``"skel"`` when the skeleton target is on.

        ``aux`` holds the collated targets of :func:`_collate_aux_targets`.
        """
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None
        skel_all = None
        aux_lists: dict[str, list] = {key: [] for key in AUX_BATCH_KEYS}

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    data, seg, _properties, transform, spatial_shape, bbox, source_bbox = (
                        self._sample_patch_box(j, i)
                    )
                    record = self._aux_record(i)
                    source_h, source_w = record.spatial_shape
                    if (source_h, source_w) != tuple(spatial_shape[-2:]):
                        raise RuntimeError(
                            f"the auxiliary sources of case {i!r} lie on a "
                            f"{record.spatial_shape} grid, not the case's preprocessed "
                            f"{tuple(spatial_shape[-2:])}"
                        )

                    cilium_map, nucleus_map = self._aux_instance_maps(i)
                    angle_rad, scale = self._sample_spatial_affine()
                    if angle_rad == 0.0 and scale == 1.0:
                        data_cropped, seg_cropped = self._image_and_seg_patch(
                            i, data, seg, transform, source_bbox
                        )
                        rows, cols = tuple(source_bbox[-2]), tuple(source_bbox[-1])
                        cilium_padded = crop_plane_padded(
                            cilium_map,
                            (rows[0] - 1, rows[1] + 1),
                            (cols[0] - 1, cols[1] + 1),
                            np.int32,
                        )
                        truncated_ids = truncated_cilium_ids_from_padded_patch(cilium_padded)
                        cilium_cropped = apply_dihedral_inplane(
                            cilium_padded[1:-1, 1:-1], transform
                        )
                        nucleus_cropped = (
                            apply_dihedral_inplane(
                                crop_plane_padded(nucleus_map, rows, cols, np.int32), transform
                            )
                            if self._compute_nucleus_distance and nucleus_map is not None
                            else None
                        )
                        patch_h, patch_w = cilium_cropped.shape

                        base_points_t = transform_base_points(
                            record.base_points, transform, source_h, source_w
                        )
                        base_points_patch = _shift_points_into_patch(
                            base_points_t, bbox[-2][0], bbox[-1][0], patch_h, patch_w
                        )
                        effective_pixel_size_um = record.pixel_size_um
                    else:
                        if not self.patch_size_was_2d:
                            raise RuntimeError(
                                "continuous 2D spatial augmentation requires 2D patches"
                            )
                        patch_h = int(bbox[-2][1] - bbox[-2][0])
                        patch_w = int(bbox[-1][1] - bbox[-1][0])
                        center_t = (
                            0.5 * (int(bbox[-2][0]) + int(bbox[-2][1]) - 1),
                            0.5 * (int(bbox[-1][0]) + int(bbox[-1][1]) - 1),
                        )
                        enc_rows_t, enc_cols_t = enclosing_source_box(
                            (patch_h, patch_w), center_t, angle_rad, scale, pad_out=1, margin=2
                        )
                        enc_rows_src, enc_cols_src = source_box_of_transformed_box(
                            enc_rows_t, enc_cols_t, transform, source_h, source_w
                        )
                        enc_source_bbox = [
                            [int(bbox[0][0]), int(bbox[0][1])],
                            list(enc_rows_src),
                            list(enc_cols_src),
                        ]

                        image_t = apply_dihedral_inplane(
                            self._crop_image(i, data, enc_source_bbox), transform
                        )[:, 0]
                        seg_t = apply_dihedral_inplane(
                            background_fill_crop_marker(
                                crop_and_pad_nd(seg, enc_source_bbox, 0, cast_cropped_to=np.int16)
                            ),
                            transform,
                        )[0, 0]
                        cilium_enc_padded = crop_plane_padded(
                            cilium_map,
                            (enc_rows_src[0] - 1, enc_rows_src[1] + 1),
                            (enc_cols_src[0] - 1, enc_cols_src[1] + 1),
                            np.int32,
                        )
                        source_truncated = truncated_cilium_ids_from_padded_patch(cilium_enc_padded)
                        cilium_t = apply_dihedral_inplane(
                            cilium_enc_padded[1:-1, 1:-1],
                            transform,
                        )
                        nucleus_t = (
                            apply_dihedral_inplane(
                                crop_plane_padded(
                                    nucleus_map, enc_rows_src, enc_cols_src, np.int32
                                ),
                                transform,
                            )
                            if self._compute_nucleus_distance and nucleus_map is not None
                            else None
                        )

                        out_center = (0.5 * (patch_h - 1), 0.5 * (patch_w - 1))
                        crop_spec = AffineWarpSpec(
                            angle_rad=angle_rad,
                            scale=scale,
                            src_center_rc=(
                                center_t[0] - enc_rows_t[0],
                                center_t[1] - enc_cols_t[0],
                            ),
                            out_center_rc=out_center,
                            out_shape=(patch_h, patch_w),
                        )
                        data_cropped = torch.from_numpy(
                            warp_image_bilinear(image_t, crop_spec)
                        ).float()
                        if self.transforms is not None:
                            data_cropped = self.transforms(image=data_cropped)["image"]

                        ri_pad, ci_pad, in_pad = build_nearest_sample_indices(
                            crop_spec, cilium_t.shape, pad_out=1
                        )
                        cilium_padded = warp_label_map_nearest(
                            cilium_t, ri_pad, ci_pad, in_pad, fill_value=0
                        )
                        cilium_cropped = np.ascontiguousarray(cilium_padded[1:-1, 1:-1])
                        ri_in = ri_pad[1:-1, 1:-1]
                        ci_in = ci_pad[1:-1, 1:-1]
                        in_in = in_pad[1:-1, 1:-1]
                        seg_warped = warp_label_map_nearest(
                            seg_t, ri_in, ci_in, in_in, fill_value=0
                        )
                        seg_cropped = torch.from_numpy(seg_warped[None]).to(torch.int16)
                        nucleus_cropped = (
                            warp_label_map_nearest(
                                nucleus_t, ri_in, ci_in, in_in, fill_value=0
                            )
                            if nucleus_t is not None
                            else None
                        )

                        patch_truncated = truncated_cilium_ids_from_padded_patch(cilium_padded)
                        truncated_ids = source_truncated | patch_truncated

                        base_points_t = transform_base_points(
                            record.base_points, transform, source_h, source_w
                        )
                        full_spec = AffineWarpSpec(
                            angle_rad=angle_rad,
                            scale=scale,
                            src_center_rc=center_t,
                            out_center_rc=out_center,
                            out_shape=(patch_h, patch_w),
                        )
                        base_points_patch = warp_base_points_affine(
                            base_points_t, forward_matrix_2x3(full_spec), (patch_h, patch_w)
                        )
                        effective_pixel_size_um = record.pixel_size_um / scale

                    # Masks are already in the transformed, cropped frame; identity
                    # re-derives every head target from them.
                    targets = rederive_aux_targets(
                        cilium_instances=cilium_cropped,
                        nucleus_instances=nucleus_cropped,
                        base_points=base_points_patch,
                        transform="identity",
                        pixel_size_um=effective_pixel_size_um,
                        excluded_cilium_ids=truncated_ids,
                        compute_nucleus_distance=self._compute_nucleus_distance,
                    )

                    data_all, seg_all = self._store_sample(
                        j, data_cropped, seg_cropped, data_all, seg_all
                    )
                    if self._compute_skeleton:
                        skel_sample = self._compute_skeleton_target(seg_cropped)
                        skel_all = self._store_skeleton(j, skel_sample, skel_all)
                    for key in AUX_BATCH_KEYS:
                        aux_lists[key].append(targets[key])

        aux = _collate_aux_targets(aux_lists)
        batch = {"data": data_all, "target": seg_all, "aux": aux, "keys": selected_keys}
        if self._compute_skeleton:
            batch["skel"] = skel_all
        return batch


def _extract_batch_endpoint_indices(
    cilium_list: list,
    candidates_list: list,
    target_list: list,
    valid_list: list,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-extract endpoint pair indices on CPU so GPU loss avoids host syncs.

    Gives the pairs, in the same order, that
    :func:`~ciliascope.training.objectives.aux_heads_loss.extract_endpoint_pairs_from_masks`
    reads from the dense masks, and refuses the same malformed targets: a
    candidate off every cilium, a cilium with other than two candidates, or
    other than one marked base. The target builder leaves a cilium whose traced
    end is off its label unsupervised, so a well-formed batch meets none of these.
    """
    batch_indices: list[int] = []
    cilium_ids: list[int] = []
    coords: list[list[list[int]]] = []
    side_targets: list[int] = []

    for b_idx, (cilia, cand, tgt, valid) in enumerate(
        zip(cilium_list, candidates_list, target_list, valid_list, strict=True)
    ):
        cilia_arr = np.asarray(cilia)
        cand_arr = np.asarray(cand, dtype=bool)
        valid_arr = np.asarray(valid, dtype=bool)
        tgt_arr = np.asarray(tgt, dtype=bool)
        if np.any(cand_arr ^ valid_arr):
            raise ValueError("endpoint-side candidate and valid masks must have identical support")
        support = cand_arr & valid_arr
        if np.any(tgt_arr & ~support):
            raise ValueError(
                "endpoint-side targets must mark the base only at valid candidate endpoints"
            )
        if not np.any(support):
            continue
        cand_rows, cand_cols = np.nonzero(support)
        cand_cids = cilia_arr[cand_rows, cand_cols]
        if np.any(cand_cids == 0):
            raise ValueError("endpoint-side candidate endpoints must belong to cilium instances")
        for cid in np.unique(cand_cids):
            sel = cand_cids == cid
            rows = cand_rows[sel]
            cols = cand_cols[sel]
            if rows.size != 2:
                raise ValueError(
                    "endpoint-side targets must have exactly two valid "
                    f"candidate endpoints per supervised cilium, got {rows.size}"
                )
            flags = tgt_arr[rows, cols]
            if int(np.count_nonzero(flags)) != 1:
                raise ValueError(
                    "endpoint-side targets must mark exactly one candidate as the base side"
                )
            batch_indices.append(b_idx)
            cilium_ids.append(int(cid))
            coords.append([[int(rows[0]), int(cols[0])], [int(rows[1]), int(cols[1])]])
            side_targets.append(int(np.flatnonzero(flags)[0]))

    if not batch_indices:
        return (
            torch.empty((0,), dtype=torch.long),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0, 2, 2), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
        )
    return (
        torch.tensor(batch_indices, dtype=torch.long),
        torch.tensor(cilium_ids, dtype=torch.int32),
        torch.tensor(coords, dtype=torch.long),
        torch.tensor(side_targets, dtype=torch.long),
    )


def _collate_aux_targets(aux_lists: dict[str, list]) -> dict[str, torch.Tensor]:
    """Stack the per-sample auxiliary target arrays into batched tensors.

    Dense per-pixel targets stack to ``(B, ...)``; the per-sample nucleus-distance
    validity flag stacks to ``(B,)``. Compact pre-extracted endpoint index tensors
    ride alongside so GPU loss computation runs vectorized with zero host syncs.
    ``base_endpoint_off_label`` is the number of cilia in the batch whose base
    point supervised nothing because a traced end lies off the cilium's label
    (:data:`~ciliascope.training.objectives.base_orientation_target.ENDPOINT_OFF_LABEL`),
    counted from each sample's ``base_endpoint_skipped``; the trainer reports it.
    """
    def _stack(key, dtype):
        return torch.stack([torch.as_tensor(np.asarray(v), dtype=dtype) for v in aux_lists[key]], dim=0)

    ep_batch_idx, ep_cilium_ids, ep_coords, ep_side_targets = _extract_batch_endpoint_indices(
        aux_lists["cilium_instances"],
        aux_lists["base_endpoint_candidates"],
        aux_lists["base_endpoint_target"],
        aux_lists["base_endpoint_valid"],
    )
    return {
        "base_endpoint_candidates": _stack("base_endpoint_candidates", torch.bool),
        "base_endpoint_target": _stack("base_endpoint_target", torch.bool),
        "base_endpoint_valid": _stack("base_endpoint_valid", torch.bool),
        "cilium_instances": _stack("cilium_instances", torch.int32),
        "nucleus_distance": _stack("nucleus_distance", torch.float32),
        "nucleus_distance_valid": torch.as_tensor(
            [bool(v) for v in aux_lists["nucleus_distance_valid"]], dtype=torch.bool
        ),
        "base_endpoint_batch_idx": ep_batch_idx,
        "base_endpoint_cilium_ids": ep_cilium_ids,
        "base_endpoint_coords": ep_coords,
        "base_endpoint_side_targets": ep_side_targets,
        "base_endpoint_off_label": torch.tensor(
            sum(
                reason == ENDPOINT_OFF_LABEL
                for skipped in aux_lists["base_endpoint_skipped"]
                for reason in skipped.values()
            ),
            dtype=torch.long,
        ),
    }
