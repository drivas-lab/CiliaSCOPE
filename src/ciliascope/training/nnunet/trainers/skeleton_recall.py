"""nnU-Net trainers with the skeleton-recall loss term.

Dice+CE plus the skeleton-recall term of the Skeleton Recall Loss method, at a
fixed weight of 1.0, engaged after the uniform Dice+CE warmup that every loss
configuration shares (``ciliascope.training.objectives.loss_warmup``). The
skeleton target is added to nnU-Net's own augmentation pipeline without
changing its sampling or augmentation, so a skeleton-recall model draws the
same patches as a Dice+CE model and differs from it only in the loss.

``nnUNetTrainerSkeletonRecall`` is the published method: the tubed skeleton
target (radius-2 diamond, masked by the ground truth), downsampled for deep
supervision by nearest neighbour as the segmentation is.
``nnUNetTrainerCenterlineRecall`` is CiliaSCOPE's variant for structures two
to three pixels wide, where the tube covers nearly the whole mask: the bare
1-px skeleton, max-pooled for deep supervision.
"""

import warnings
from typing import List, Tuple, Union

import numpy as np
import torch
from torch import autocast

from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss, get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context

from ciliascope.training.nnunet.loaders.skeleton import nnUNetDataLoaderSkel
from ciliascope.training.nnunet.trainers.seeded_base import nnUNetTrainerSeeded
from ciliascope.training.nnunet.trainers.settings_record import (
    ResolvedSetting,
    fixed_setting,
    variable_setting,
)
from ciliascope.training.objectives.skeleton_recall import (
    DC_SkelREC_and_CE_loss,
    DownsampleSkelForDSTransform,
    SkeletonTransform,
)
from ciliascope.training.objectives.loss_warmup import (
    WARMUP_EPOCHS_ENV,
    addon_weight_for_epoch,
    resolve_warmup_epochs,
)


def _inject_skeleton_transforms(composed: ComposeTransforms,
                                deep_supervision_scales: Union[List, Tuple, None],
                                *, do_tube: bool, pooling: str) -> ComposeTransforms:
    """Add the skeleton-recall targets to a stock nnU-Net transform pipeline.

    The pipeline's sampling and augmentation are unchanged; ``composed`` is
    modified in place and returned. SkeletonTransform runs once the
    segmentation is finalized (right before the segmentation is downsampled for
    deep supervision), and, when deep supervision is active,
    DownsampleSkelForDSTransform produces the matching skeleton pyramid so the
    loss wrapper zips skel against the segmentation targets scale for scale.
    Without deep supervision the skeleton is appended as a single
    full-resolution target.
    """
    transforms = composed.transforms
    ds_index = next((i for i, t in enumerate(transforms) if isinstance(t, DownsampleSegForDSTransform)), None)
    if ds_index is None:
        # no deep supervision: skeleton is a single full-resolution target
        transforms.append(SkeletonTransform(do_tube=do_tube))
    else:
        transforms.insert(ds_index, SkeletonTransform(do_tube=do_tube))
        # segmentation downsample now sits at ds_index + 1; place the skeleton downsample after it
        transforms.insert(
            ds_index + 2,
            DownsampleSkelForDSTransform(ds_scales=deep_supervision_scales, pooling=pooling),
        )
    return composed


class nnUNetTrainerSkeletonRecall(nnUNetTrainerSeeded):
    """Dice+CE plus the skeleton-recall term over the tubed skeleton (the published method).

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    (seed, epoch budget, resumable random state and their environment variables
    are the base's). What changes:

    * loss: ``DC_SkelREC_and_CE_loss`` minimises
      ``CE - soft Dice - w * soft skeleton recall``
      (Dice and recall with ``smooth=1e-5``, background not
      scored, nnU-Net's ``batch_dice`` setting), wrapped for deep supervision
      with nnU-Net's weights 1/2**i normalised to sum 1 and the
      lowest-resolution output weighted 0;
    * w is 0 for epochs ``0 .. K-1`` and ``weight_srec`` = 1 from epoch ``K``,
      ``K`` read from ``CILIASCOPE_LOSS_WARMUP_EPOCHS`` (default 25);
    * targets: a ``"skel"`` target is added to the training and validation
      pipelines (:func:`_inject_skeleton_transforms`) and carried by
      :class:`~ciliascope.training.nnunet.loaders.skeleton.nnUNetDataLoaderSkel`;
    * training steps clip gradients at norm 12 as upstream does, with the
      skeleton target passed to the loss.

    Schedule, optimizer, network and augmentation are upstream's, with
    photometric augmentation restricted to fluorescence channels as in the base.

    Attributes
    ----------
    skeleton_tube : bool
        Whether the target is the tubed skeleton (True here).
    skeleton_pooling : str
        How the skeleton is downsampled for deep supervision (``"nearest"``
        here).
    weight_srec : float
        Weight of the skeleton-recall term once engaged.
    loss_warmup_epochs : int
        The warmup length ``K``.

    Raises
    ------
    NotImplementedError
        At construction, if the dataset is trained on regions.
    """

    #: The published target: the tubed skeleton, nearest-neighbour pyramid.
    skeleton_tube = True
    skeleton_pooling = "nearest"

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Target post-warmup weight (the Skeleton Recall Loss reference fixes it at 1.0);
        # the active weight applied each epoch is gated to zero for the first
        # ``loss_warmup_epochs`` epochs, the Dice+CE warmup every loss configuration shares.
        self.weight_srec = 1
        self.loss_warmup_epochs = resolve_warmup_epochs()
        if self.label_manager.has_regions:
            raise NotImplementedError("trainer not implemented for regions")

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The base's settings, with the recall weight, the warmup and the skeleton target."""
        return {
            **super().trainer_settings(),
            "skeleton_recall_weight": fixed_setting(self.weight_srec),
            "loss_warmup_epochs": variable_setting(self.loss_warmup_epochs, WARMUP_EPOCHS_ENV),
            "skeleton_tube": fixed_setting(bool(type(self).skeleton_tube)),
            "skeleton_pooling": fixed_setting(str(type(self).skeleton_pooling)),
        }

    def _build_loss(self):
        """Build the Dice + CE + skeleton-recall loss, with deep-supervision weights when enabled."""
        if self.label_manager.ignore_label is not None:
            warnings.warn('Support for ignore label with Skeleton Recall is experimental and may not work as expected')
        # Build with the epoch-gated active weight (zero during warmup) so the
        # objective is correct even before the first on_train_epoch_start; the
        # target weight is preserved on self.weight_srec and reapplied each epoch.
        active_weight_srec = addon_weight_for_epoch(
            self.current_epoch, self.loss_warmup_epochs, self.weight_srec
        )
        loss = DC_SkelREC_and_CE_loss(soft_dice_kwargs={'batch_dice': self.configuration_manager.batch_dice,
                                                        'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
                                      soft_skelrec_kwargs={'batch_dice': self.configuration_manager.batch_dice,
                                                           'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
                                      ce_kwargs={}, weight_ce=1, weight_dice=1, weight_srec=active_weight_srec,
                                      ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
        # Direct handle so the gate reaches the compound without unwrapping the
        # deep-supervision wrapper.
        self._skelrec_compound = loss

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()

            # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
            # this gives higher resolution outputs more weight in the loss
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0

            # the lowest-resolution output gets weight 0. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            # now wrap the loss
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    def on_train_epoch_start(self):
        """Set the skeleton-recall weight for this epoch from the warmup gate and log when it engages."""
        super().on_train_epoch_start()
        # Uniform Dice+CE warmup: hold the skeleton-recall term at zero for the
        # first ``loss_warmup_epochs`` epochs, then engage its fixed weight. The
        # compound short-circuits the skeleton-recall computation while the weight
        # is zero. Re-derived from self.current_epoch every epoch, so a checkpoint
        # resume lands in the right regime.
        active_weight_srec = addon_weight_for_epoch(
            self.current_epoch, self.loss_warmup_epochs, self.weight_srec
        )
        self._skelrec_compound.weight_srec = active_weight_srec
        if self.current_epoch == 0 and self.loss_warmup_epochs > 0:
            self.print_to_log_file(
                f"Skeleton-recall term held at zero for a {self.loss_warmup_epochs}-epoch "
                f"Dice+CE warmup; engages at epoch {self.loss_warmup_epochs} with "
                f"weight {self.weight_srec}"
            )
        elif self.current_epoch == self.loss_warmup_epochs and self.loss_warmup_epochs > 0:
            self.print_to_log_file(
                f"Skeleton-recall term engaged at epoch {self.current_epoch} with weight "
                f"{self.weight_srec}"
            )

    @classmethod
    def get_training_transforms(
            cls,
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        """Return upstream's training transforms with the skeleton target added."""
        composed = nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=use_mask_for_norm, is_cascaded=is_cascaded, foreground_labels=foreground_labels,
            regions=regions, ignore_label=ignore_label)
        return _inject_skeleton_transforms(
            composed, deep_supervision_scales, do_tube=cls.skeleton_tube, pooling=cls.skeleton_pooling,
        )

    @classmethod
    def get_validation_transforms(
            cls,
            deep_supervision_scales: Union[List, Tuple, None],
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        """Return upstream's validation transforms with the skeleton target added."""
        composed = nnUNetTrainer.get_validation_transforms(
            deep_supervision_scales, is_cascaded=is_cascaded, foreground_labels=foreground_labels,
            regions=regions, ignore_label=ignore_label)
        return _inject_skeleton_transforms(
            composed, deep_supervision_scales, do_tube=cls.skeleton_tube, pooling=cls.skeleton_pooling,
        )

    def get_dataloaders(self):
        """Build the base's loaders with :class:`nnUNetDataLoaderSkel`, which carries the skeleton target."""
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        from ciliascope.training.nnunet.photometric_augmentation import (
            fluorescence_channel_indices,
            restrict_photometric_transforms_to_channels,
        )

        fluor_channels = fluorescence_channel_indices(
            self.dataset_json, self.num_input_channels
        )
        if len(fluor_channels) < self.num_input_channels:
            tr_transforms = restrict_photometric_transforms_to_channels(
                tr_transforms, fluor_channels
            )

        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoaderSkel(dataset_tr, self.batch_size,
                                     initial_patch_size,
                                     self.configuration_manager.patch_size,
                                     self.label_manager,
                                     oversample_foreground_percent=self.oversample_foreground_percent,
                                     sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                     probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoaderSkel(dataset_val, self.batch_size,
                                      self.configuration_manager.patch_size,
                                      self.configuration_manager.patch_size,
                                      self.label_manager,
                                      oversample_foreground_percent=self.oversample_foreground_percent,
                                      sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                      probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    def train_step(self, batch: dict) -> dict:
        """Upstream's training step, with the batch's skeleton target passed to the loss."""
        data = batch['data']
        target = batch['target']
        skel = batch['skel']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
            skel = [i.to(self.device, non_blocking=True) for i in skel]
        else:
            target = target.to(self.device, non_blocking=True)
            skel = skel.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l = self.loss(output, target, skel)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        """Upstream's validation step, with the batch's skeleton target passed to the loss."""
        data = batch['data']
        target = batch['target']
        skel = batch['skel']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
            skel = [i.to(self.device, non_blocking=True) for i in skel]
        else:
            target = target.to(self.device, non_blocking=True)
            skel = skel.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target, skel)

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float16)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}


class nnUNetTrainerSkeletonRecall_1epoch(nnUNetTrainerSkeletonRecall):
    """One-epoch skeleton-recall trainer for an end-to-end check of the training path.

    Extends :class:`nnUNetTrainerSkeletonRecall` and changes only
    ``num_epochs``, set to 1 after the parent constructor (overriding
    ``CILIASCOPE_MAX_EPOCHS``). Objective, data loading and augmentation are
    the parent's; the single epoch proves the train -> predict -> score path on
    one GPU node. Not meant to produce a usable model.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1


class nnUNetTrainerSkeletonRecall_3epochs(nnUNetTrainerSkeletonRecall):
    """Three-epoch skeleton-recall trainer for an end-to-end check of the warmup gate.

    Extends :class:`nnUNetTrainerSkeletonRecall` and changes only
    ``num_epochs``, set to 3 after the parent constructor (overriding
    ``CILIASCOPE_MAX_EPOCHS``). Objective, data loading, augmentation and
    warmup gate are the parent's. With a one-epoch warmup
    (CILIASCOPE_LOSS_WARMUP_EPOCHS=1) this exercises both regimes on a single
    GPU node: epoch 0 is Dice+CE only (the skeleton-recall term held at zero
    and its computation short-circuited), and epochs 1-2 run with the term
    engaged. Not meant to produce a usable model.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 3


class nnUNetTrainerCenterlineRecall(nnUNetTrainerSkeletonRecall):
    """The skeleton-recall loss over the bare 1-px centreline.

    Extends :class:`nnUNetTrainerSkeletonRecall` (same loss, weights, warmup,
    schedule and environment variables) and changes only the target
    (``skeleton_tube = False``, ``skeleton_pooling = "max"``): the skeleton without
    its tube, max-pooled for deep supervision so the line stays present at
    coarse scales. On cilia two to three pixels wide the published tube covers
    nearly the whole mask, which makes its recall term close to a second Dice
    recall; the centreline keeps the term about connectivity.
    """

    skeleton_tube = False
    skeleton_pooling = "max"
