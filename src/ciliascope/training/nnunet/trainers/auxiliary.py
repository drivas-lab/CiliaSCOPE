"""Multi-head auxiliary-output trainer for the cilium model.

A cilium segmentation network can also learn, off the same decoder, which end of
each cilium is the base. ``nnUNetTrainerAuxHeads`` wires the headless-core
pieces (the multi-head network, the compound objective, the in-frame target
re-derivation, and the whole-image scorer) onto nnU-Net's training loop; its
class docstring lists what it changes and the variables it reads.

``nnUNetTrainerRestrictedAug``, the segmentation-only network trained under the
same dihedral augmentation, lives here too, with the one-epoch variants of both.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from torch import autocast

from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
    NonDetMultiThreadedAugmenter,
)
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

from nnunetv2.paths import nnUNet_raw
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss, get_tp_fp_fn_tn
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context, empty_cache

from ciliascope.training.nnunet.aux_case_resampling import preprocessed_aux_sources
from ciliascope.training.nnunet.aux_held_out_scoring import (
    held_out_aux_items,
    person_checked_basal_records,
)
from ciliascope.training.objectives.aux_heads_loss import (
    AUX_HEAD_SELECTIONS,
    AUX_TASK_NAMES,
    aux_head_weights_for_selection,
    compute_aux_head_losses,
)
from ciliascope.training.objectives.loss_warmup import (
    WARMUP_EPOCHS_ENV,
    addon_weight_for_epoch,
    resolve_warmup_epochs,
)
from ciliascope.training.objectives.skeleton_recall import DC_SkelREC_and_CE_loss
from ciliascope.training.nnunet.aux_heads_network import build_aux_heads_network
from ciliascope.training.nnunet.aux_heads_scoring import score_multihead_whole_image
from ciliascope.training.nnunet.inference_mirroring import trainer_forward_settings
from ciliascope.training.nnunet.aux_source_store import (
    aux_source_store_dir,
    ensure_aux_source_store,
)
from ciliascope.io.yaml_files import write_yaml
from ciliascope.training.objectives.aux_target_derivation import rederive_aux_targets
from ciliascope.training.nnunet.aux_target_sidecar import (
    AUX_SIDECAR_DIRNAME,
    read_aux_target_sidecar,
)
from ciliascope.training.nnunet.loaders.aux_heads import nnUNetDataLoaderAuxHeads
from ciliascope.training.nnunet.loaders.dihedral import nnUNetDataLoaderDihedral
from ciliascope.training.nnunet.photometric_augmentation import (
    build_nnunet_photometric_transforms,
    fluorescence_channel_indices,
)
from ciliascope.training.nnunet.trainers.seeded_base import (
    CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV,
    nnUNetTrainerSeeded,
    resolve_float_env,
)
from ciliascope.training.nnunet.trainers.settings_record import (
    ResolvedSetting,
    fixed_setting,
    variable_setting,
)
from ciliascope.training.objectives.multitask_loss import FixedWeightedMultiTaskLoss

AUX_HEADS_SELECTION_ENV = "CILIASCOPE_AUX_HEADS"
BASE_LOSS_WEIGHT_ENV = "CILIASCOPE_BASE_LOSS_WEIGHT"
INCLUDE_PREDICTED_BASAL_BODIES_ENV = "CILIASCOPE_INCLUDE_PREDICTED_BASAL_BODIES"
AUX_SPATIAL_AUG_ENV = "CILIASCOPE_AUX_SPATIAL_AUG"
AUX_SKELETON_RECALL_ENV = "CILIASCOPE_AUX_SKELETON_RECALL"
AUX_SKELETON_RECALL_WEIGHT_ENV = "CILIASCOPE_AUX_SKELETON_RECALL_WEIGHT"
DEFAULT_AUX_SKELETON_RECALL_WEIGHT = 1.0
_ALLOWED_SELECTIONS = AUX_HEAD_SELECTIONS


def _resolve_bool_env(env_name: str, *, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise RuntimeError(f"{env_name} must be boolean (0/1/true/false), got {raw!r}")


def _resolve_base_loss_weight() -> float | None:
    return resolve_float_env(BASE_LOSS_WEIGHT_ENV, None)


def _resolve_skeleton_recall_weight() -> float:
    return resolve_float_env(AUX_SKELETON_RECALL_WEIGHT_ENV, DEFAULT_AUX_SKELETON_RECALL_WEIGHT)


def _resolve_include_predicted_basal_bodies() -> bool:
    # Saved suggested basal-body points supervise like a person's unless the
    # variable is set to a false value.
    return _resolve_bool_env(INCLUDE_PREDICTED_BASAL_BODIES_ENV, default=True)


def _resolve_head_selection() -> str:
    raw = os.environ.get(AUX_HEADS_SELECTION_ENV)
    if raw is None or not raw.strip():
        raise RuntimeError(
            f"{AUX_HEADS_SELECTION_ENV} must select which auxiliary heads carry a "
            f"nonzero weight, one of {list(_ALLOWED_SELECTIONS)}; it has no default "
            "because it names the arm under test"
        )
    selection = raw.strip()
    if selection not in _ALLOWED_SELECTIONS:
        raise RuntimeError(
            f"{AUX_HEADS_SELECTION_ENV}={selection!r} is not a known auxiliary-head "
            f"selection; expected one of {list(_ALLOWED_SELECTIONS)}"
        )
    return selection


class _CaseSource:
    """The training and validation datasets read as one, by case id."""

    def __init__(self, *datasets) -> None:
        self._datasets = datasets

    def load_case(self, case_id):
        for dataset in self._datasets:
            if case_id in dataset.identifiers:
                return dataset.load_case(case_id)
        raise KeyError(f"case {case_id!r} is in neither the training nor the validation set")


def _unwrap_network(network):
    """The underlying multi-head module behind torch.compile / DDP wrappers."""
    module = network
    for attribute in ("_orig_mod", "module"):
        inner = getattr(module, attribute, None)
        if inner is not None:
            module = inner
    return module


class nnUNetTrainerAuxHeads(nnUNetTrainerSeeded):
    """Cilium segmentation with a base-endpoint head and a nucleus signed-distance head.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    (seed, epoch budget, resumable random state and their environment variables
    are the base's; schedule and optimizer are upstream's). What changes:

    * network: :func:`~ciliascope.training.nnunet.aux_heads_network.build_aux_heads_network`,
      the plan-configured network with two 1x1 heads (``base_heatmap``,
      ``nucleus_distance``) on its finest decoder feature; the segmentation
      branch is identical to the unwrapped network's;
    * loss: ``sum_t w_t * L_t`` over ``seg``, ``base`` and ``nucleus_distance``
      (``FixedWeightedMultiTaskLoss``). ``L_seg`` is nnU-Net's deep-supervised
      Dice+CE, or with ``CILIASCOPE_AUX_SKELETON_RECALL`` the skeleton-recall
      compound over the bare 1-px skeleton (max-pooled for deep supervision,
      the Dice+CE warmup gate of ``nnUNetTrainerSkeletonRecall``, and the
      recall weight from ``CILIASCOPE_AUX_SKELETON_RECALL_WEIGHT``). The
      weights are ``w_seg = 1.0``, ``w_base = 0.1`` (or
      ``CILIASCOPE_BASE_LOSS_WEIGHT``) and ``w_nucleus_distance = 0.001``, a
      head not selected by ``CILIASCOPE_AUX_HEADS`` carrying 0. Each supervised
      head's mean unweighted training loss is logged every epoch;
    * augmentation and targets: :class:`~ciliascope.training.nnunet.loaders.aux_heads.nnUNetDataLoaderAuxHeads`
      replaces nnU-Net's pipeline. Each training sample takes one random
      element of the dihedral group D4, then (by default) a continuous
      rotation and scaling (the ``spatial_affine`` defaults: rotation with
      p = 0.2 over (-pi, pi), scaling with p = 0.2 over 0.7 to 1.4), then
      nnU-Net's photometric steps on the
      fluorescence channels only; the head targets are re-derived in the
      augmented frame. Validation patches are unaugmented. For 2D patches the
      checkpoint declares both in-plane axes for inference mirroring;
    * final validation: :meth:`perform_actual_validation` scores the heads on
      whole images and writes two YAML panels instead of running nnU-Net's
      segmentation predictor.

    Environment variables (beyond the base's):

    ``CILIASCOPE_AUX_HEADS``
        Required: ``base`` or ``base_nucleus_distance``.
    ``CILIASCOPE_BASE_LOSS_WEIGHT``
        Finite non-negative float replacing ``w_base``; unset keeps 0.1.
    ``CILIASCOPE_INCLUDE_PREDICTED_BASAL_BODIES``
        Boolean, default true: saved suggested basal-body points supervise
        the base head like a person's.
    ``CILIASCOPE_AUX_SPATIAL_AUG``
        Boolean, default true: the continuous rotation and scaling after the
        dihedral transform.
    ``CILIASCOPE_AUX_SKELETON_RECALL``
        Boolean, default false.
    ``CILIASCOPE_AUX_SKELETON_RECALL_WEIGHT``
        Finite non-negative float, default 1.0.
    ``CILIASCOPE_LOSS_WARMUP_EPOCHS``
        Read only with skeleton recall on; default 25.

    Attributes
    ----------
    trains_on_dihedral_group : bool
        True: read by the inference-mirroring rule, so a checkpoint that
        declares no mirroring axes is mirrored over both 2D axes.
    head_selection : str
        The value of ``CILIASCOPE_AUX_HEADS``.
    aux_task_weights : dict[str, float]
        ``{"seg", "base", "nucleus_distance"}`` weights.

    Raises
    ------
    NotImplementedError
        At construction, if the dataset is trained on regions.
    RuntimeError
        At construction, if a variable above is missing or malformed.
    """

    #: Every training patch takes a random element of the dihedral group D4,
    #: flips included, so a checkpoint that declares no inference mirroring
    #: axes is read over both 2D axes.
    trains_on_dihedral_group = True

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        super().__init__(plans, configuration, fold, dataset_json, device)
        if self.label_manager.has_regions:
            raise NotImplementedError(
                "the auxiliary-head arm is defined for softmax label training, not "
                "region training"
            )
        self.head_selection = _resolve_head_selection()
        self.base_loss_weight_override = _resolve_base_loss_weight()
        self.include_predicted_basal_bodies = _resolve_include_predicted_basal_bodies()
        self.spatial_augment = _resolve_bool_env(AUX_SPATIAL_AUG_ENV, default=True)
        self.use_skeleton_recall = _resolve_bool_env(AUX_SKELETON_RECALL_ENV, default=False)
        self.weight_srec = _resolve_skeleton_recall_weight()
        self.loss_warmup_epochs = resolve_warmup_epochs() if self.use_skeleton_recall else 0
        self._skelrec_compound = None
        self.aux_task_weights = aux_head_weights_for_selection(
            self.head_selection,
            base_weight=self.base_loss_weight_override,
        )

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The base's settings, with the head selection, loss weights, augmentation and supervision.

        The loss weights are the ones the multi-task loss is built with. The loss
        warmup is read only when skeleton recall is on; otherwise it is recorded
        as fixed at the 0 the trainer holds.
        """
        weights = self.aux_task_weights
        warmup = (
            variable_setting(self.loss_warmup_epochs, WARMUP_EPOCHS_ENV)
            if self.use_skeleton_recall
            else fixed_setting(self.loss_warmup_epochs)
        )
        return {
            **super().trainer_settings(),
            "auxiliary_heads": variable_setting(self.head_selection, AUX_HEADS_SELECTION_ENV),
            "segmentation_loss_weight": fixed_setting(float(weights["seg"])),
            "base_loss_weight": variable_setting(float(weights["base"]), BASE_LOSS_WEIGHT_ENV),
            "nucleus_distance_loss_weight": fixed_setting(float(weights["nucleus_distance"])),
            "include_predicted_basal_bodies": variable_setting(
                bool(self.include_predicted_basal_bodies), INCLUDE_PREDICTED_BASAL_BODIES_ENV
            ),
            "dihedral_augmentation": fixed_setting(bool(type(self).trains_on_dihedral_group)),
            "continuous_spatial_augmentation": variable_setting(bool(self.spatial_augment), AUX_SPATIAL_AUG_ENV),
            "skeleton_recall": variable_setting(bool(self.use_skeleton_recall), AUX_SKELETON_RECALL_ENV),
            "skeleton_recall_weight": variable_setting(float(self.weight_srec), AUX_SKELETON_RECALL_WEIGHT_ENV),
            "loss_warmup_epochs": warmup,
        }

    @staticmethod
    def build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision: bool = True,
    ):
        """Build the multi-head network (:func:`build_aux_heads_network`) in place of upstream's."""
        return build_aux_heads_network(
            plans_manager,
            configuration_manager,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
        )

    def _build_loss(self):
        """Build the segmentation loss and the multi-task combiner; return the segmentation loss."""
        # The segmentation term is nnU-Net's own deep-supervised Dice+CE, or
        # DC_SkelREC_and_CE_loss (1-px skeleton recall + max-pool DS) when
        # CILIASCOPE_AUX_SKELETON_RECALL=1; the compound combiner weights it against
        # the auxiliary-head losses with deselected heads zeroed by head selection.
        if getattr(self, "use_skeleton_recall", False):
            weight_srec = float(getattr(self, "weight_srec", DEFAULT_AUX_SKELETON_RECALL_WEIGHT))
            warmup = int(getattr(self, "loss_warmup_epochs", 0))
            active_weight_srec = addon_weight_for_epoch(
                self.current_epoch, warmup, weight_srec
            )
            seg_loss = DC_SkelREC_and_CE_loss(
                soft_dice_kwargs={
                    "batch_dice": self.configuration_manager.batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": self.is_ddp,
                },
                soft_skelrec_kwargs={
                    "batch_dice": self.configuration_manager.batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": self.is_ddp,
                },
                ce_kwargs={},
                weight_ce=1,
                weight_dice=1,
                weight_srec=active_weight_srec,
                ignore_label=self.label_manager.ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
            self._skelrec_compound = seg_loss
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                weights[-1] = 0
                weights = weights / weights.sum()
                seg_loss = DeepSupervisionWrapper(seg_loss, weights)
        else:
            self._skelrec_compound = None
            seg_loss = super()._build_loss()
        self.aux_loss_combiner = FixedWeightedMultiTaskLoss(
            seg_loss=seg_loss,
            task_weights=self.aux_task_weights,
        )
        return seg_loss

    def on_train_epoch_start(self):
        """With skeleton recall on, set this epoch's recall weight from the warmup gate."""
        super().on_train_epoch_start()
        if getattr(self, "use_skeleton_recall", False) and getattr(self, "_skelrec_compound", None) is not None:
            weight_srec = float(getattr(self, "weight_srec", DEFAULT_AUX_SKELETON_RECALL_WEIGHT))
            warmup = int(getattr(self, "loss_warmup_epochs", 0))
            active_weight_srec = addon_weight_for_epoch(
                self.current_epoch, warmup, weight_srec
            )
            self._skelrec_compound.weight_srec = active_weight_srec
            if self.current_epoch == 0 and warmup > 0:
                self.print_to_log_file(
                    f"Aux skeleton-recall term held at zero for a {warmup}-epoch "
                    f"Dice+CE warmup; engages at epoch {warmup} with weight {weight_srec}"
                )
            elif self.current_epoch == warmup and warmup > 0:
                self.print_to_log_file(
                    f"Aux skeleton-recall term engaged at epoch {self.current_epoch} "
                    f"with weight {weight_srec}"
                )

    # -- dataloaders --------------------------------------------------------------

    def _aux_sidecar_dir(self):
        return join(nnUNet_raw, self.plans_manager.dataset_name, AUX_SIDECAR_DIRNAME)

    def _aux_loader_kwargs(self, dataset_tr, dataset_val, deep_supervision_scales) -> dict:
        """Write the auxiliary-source store, then the arguments its loaders take.

        The store is brought up to date here, in the trainer's process and before
        any loader or augmentation worker exists, so the instance masks are moved
        onto each case's preprocessed grid once per run instead of once per worker
        and case. The loaders receive the case-to-entry mapping resolved here and
        read nothing else. The store lives in nnU-Net's configuration folder, so a
        folder this job cannot write stops it here with an error naming the folder.
        Nothing here draws from a random generator, so the loaders are built from
        the same generator states with or without a rebuild.
        """
        store_dir = aux_source_store_dir(self.preprocessed_dataset_folder)
        entries = ensure_aux_source_store(
            store_dir,
            sidecar_dir=self._aux_sidecar_dir(),
            dataset=_CaseSource(dataset_tr, dataset_val),
            case_ids=[*dataset_tr.identifiers, *dataset_val.identifiers],
            transpose_forward=self.plans_manager.transpose_forward,
            target_spacing=self.configuration_manager.spacing,
            resampling_fn_seg=self.configuration_manager.resampling_fn_seg,
            chunk_shape=self.configuration_manager.patch_size,
            include_predicted_basal_bodies=self.include_predicted_basal_bodies,
        )
        return dict(
            aux_source_entries=entries.paths,
            deep_supervision_scales=deep_supervision_scales,
            compute_nucleus_distance=bool(
                self.aux_task_weights.get("nucleus_distance", 0.0) > 0.0
            ),
            compute_skeleton=bool(getattr(self, "use_skeleton_recall", False)),
        )

    def _photometric_training_transforms(self):
        """Channel-selective nnU-Net photometric transforms for fluorescence channels only."""
        channels = fluorescence_channel_indices(self.dataset_json, self.num_input_channels)
        return build_nnunet_photometric_transforms(channel_indices=channels)

    def get_dataloaders(self):
        """Write the auxiliary-source store, then build the multi-head training and validation loaders."""
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        if len(patch_size) == 2:
            self.inference_allowed_mirroring_axes = (0, 1)
        deep_supervision_scales = self._get_deep_supervision_scales()
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        aux_kwargs = self._aux_loader_kwargs(dataset_tr, dataset_val, deep_supervision_scales)
        spatial_aug = bool(getattr(self, "spatial_augment", True))
        self.print_to_log_file(
            f"nnUNetTrainerAuxHeads config: head_selection={self.head_selection}, "
            f"aux_task_weights={self.aux_task_weights}, spatial_augment={spatial_aug}, "
            f"use_skeleton_recall={bool(getattr(self, 'use_skeleton_recall', False))}, "
            f"weight_srec={getattr(self, 'weight_srec', DEFAULT_AUX_SKELETON_RECALL_WEIGHT)}, "
            f"loss_warmup_epochs={getattr(self, 'loss_warmup_epochs', 0)}"
        )
        dl_tr = nnUNetDataLoaderAuxHeads(
            dataset_tr,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=self._photometric_training_transforms(),
            probabilistic_oversampling=self.probabilistic_oversampling,
            dihedral_augment=True,
            spatial_augment=spatial_aug,
            **aux_kwargs,
        )
        dl_val = nnUNetDataLoaderAuxHeads(
            dataset_val,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=None,
            probabilistic_oversampling=self.probabilistic_oversampling,
            dihedral_augment=False,
            spatial_augment=False,
            **aux_kwargs,
        )

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    # -- train / val steps --------------------------------------------------------

    _PRE_EXTRACTED_ENDPOINT_KEYS = (
        "base_endpoint_batch_idx",
        "base_endpoint_cilium_ids",
        "base_endpoint_coords",
        "base_endpoint_side_targets",
    )
    _DENSE_ENDPOINT_MASK_KEYS = frozenset(
        {"base_endpoint_candidates", "base_endpoint_target", "base_endpoint_valid"}
    )
    _NUCLEUS_DISTANCE_KEYS = frozenset({"nucleus_distance", "nucleus_distance_valid"})
    #: Bookkeeping the loader adds to a batch, read on the host and never by the loss.
    _OFF_LABEL_COUNT_KEY = "base_endpoint_off_label"

    def _aux_to_device(self, aux: dict) -> dict:
        skip_keys: set[str] = {self._OFF_LABEL_COUNT_KEY}
        if all(k in aux for k in self._PRE_EXTRACTED_ENDPOINT_KEYS):
            skip_keys.update(self._DENSE_ENDPOINT_MASK_KEYS)
        if self.aux_task_weights.get("nucleus_distance", 0.0) == 0.0:
            skip_keys.update(self._NUCLEUS_DISTANCE_KEYS)
        return {
            key: value.to(self.device, non_blocking=True)
            for key, value in aux.items()
            if key not in skip_keys
        }

    def _skel_to_device(self, skel):
        if skel is None:
            return None
        if isinstance(skel, list):
            return [s.to(self.device, non_blocking=True) for s in skel]
        return skel.to(self.device, non_blocking=True)

    def _compound_loss_terms(self, output: dict, target, aux: dict, skel=None):
        """The weighted compound loss and the unweighted loss of each auxiliary head."""
        if getattr(self, "use_skeleton_recall", False):
            if skel is None:
                raise ValueError(
                    "skeleton target ('skel') is required when use_skeleton_recall=True"
                )
            seg_loss = self.loss(output["seg"], target, skel)
        else:
            seg_loss = self.loss(output["seg"], target)
        aux_losses = compute_aux_head_losses(output, aux)
        return self.aux_loss_combiner({"seg": seg_loss, **aux_losses}), aux_losses

    def _compound_loss(self, output: dict, target, aux: dict, skel=None) -> torch.Tensor:
        return self._compound_loss_terms(output, target, aux, skel=skel)[0]

    def _supervised_aux_heads(self):
        return tuple(name for name in AUX_TASK_NAMES if self.aux_task_weights[name] > 0.0)

    def train_step(self, batch: dict) -> dict:
        """Upstream's training step on the compound loss; also returns each supervised head's loss."""
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        skel = (
            self._skel_to_device(batch.get("skel"))
            if getattr(self, "use_skeleton_recall", False)
            else None
        )
        aux = self._aux_to_device(batch["aux"])

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            loss, aux_losses = self._compound_loss_terms(output, target, aux, skel=skel)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return self._train_step_result(
            loss, aux_losses, off_label=batch["aux"][self._OFF_LABEL_COUNT_KEY]
        )

    def _train_step_result(
        self, loss: torch.Tensor, aux_losses: dict, *, off_label: torch.Tensor
    ) -> dict:
        """The step's training loss, each supervised head's unweighted loss, and the
        number of cilia the batch left without base supervision because a traced end
        lies off the cilium's label."""
        result = {"loss": loss.detach().cpu().numpy(), self._OFF_LABEL_COUNT_KEY: int(off_label)}
        for name in self._supervised_aux_heads():
            result[f"{name}_head_loss"] = aux_losses[name].detach().cpu().numpy()
        return result

    def on_train_epoch_end(self, train_outputs):
        """Log each supervised auxiliary head's mean unweighted training loss, and the
        cilia left without base supervision because a traced end lies off the label.

        nnU-Net logs only the compound loss, in which a head at a 0.1 or 0.001
        weight is invisible beside segmentation, so whether the head learns
        would otherwise be unreadable from the run. The means and the count are
        over this process's training batches of the epoch; a cilium drawn in
        several batches is counted once per batch.
        """
        super().on_train_epoch_end(train_outputs)
        off_label = [
            int(output[self._OFF_LABEL_COUNT_KEY])
            for output in train_outputs
            if self._OFF_LABEL_COUNT_KEY in output
        ]
        if off_label:
            self.print_to_log_file(
                f"train base supervision skipped for {sum(off_label)} cilia whose traced "
                f"end lies off the cilium's label ({sum(1 for n in off_label if n)} of "
                f"{len(off_label)} batches)"
            )
        for name in self._supervised_aux_heads():
            key = f"{name}_head_loss"
            values = [float(output[key]) for output in train_outputs if key in output]
            if values:
                self.print_to_log_file(
                    f"train {name} head loss {np.mean(values):.4f} "
                    f"(unweighted, mean of {len(values)} batches)"
                )

    def validation_step(self, batch: dict) -> dict:
        """Compound validation loss, and upstream's online Dice counts from the segmentation output alone."""
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        skel = (
            self._skel_to_device(batch.get("skel"))
            if getattr(self, "use_skeleton_recall", False)
            else None
        )
        aux = self._aux_to_device(batch["aux"])

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            loss = self._compound_loss(output, target, aux, skel=skel)

        # Online segmentation Dice (the green line) from the seg head only, exactly as
        # the base trainer computes it -- the auxiliary heads do not enter this metric.
        seg_output = output["seg"]
        seg_target = target
        if self.enable_deep_supervision:
            seg_output = seg_output[0]
            seg_target = seg_target[0]
        axes = [0] + list(range(2, seg_output.ndim))
        seg_argmax = seg_output.argmax(1)[:, None]
        predicted_onehot = torch.zeros(seg_output.shape, device=seg_output.device, dtype=torch.float16)
        predicted_onehot.scatter_(1, seg_argmax, 1)
        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_onehot, seg_target, axes=axes, mask=None)
        return {
            "loss": loss.detach().cpu().numpy(),
            "tp_hard": tp.detach().cpu().numpy()[1:],
            "fp_hard": fp.detach().cpu().numpy()[1:],
            "fn_hard": fn.detach().cpu().numpy()[1:],
        }

    # -- whole-image auxiliary scoring -------------------------------------------

    def _withhold_planes(self, image_chw):
        """Hook for trainers scored under a reduced-input contract; identity here.

        The pericentrin masked-input trainers override this to withhold the
        privileged plane so both the held-out and the selection-set panels are
        scored under the same two-channel-equivalent contract.
        """
        return image_chw

    def network_input_channel_count(self) -> int:
        """The channels this trainer's network reads: the exported dataset's here.

        A trainer whose withholding hook appends a plane the export does not carry
        overrides this, so a scorer forms the input the network was trained on.
        """
        return len(self.dataset_json["channel_names"])

    def _raw_dataset_dir(self):
        return join(nnUNet_raw, self.plans_manager.dataset_name)

    def _preprocess_raw_case(self, image_files):
        """Preprocess one raw held-out case exactly as inference would."""
        preprocessor = self.configuration_manager.preprocessor_class(verbose=False)
        data, _seg, properties = preprocessor.run_case(
            list(image_files),
            None,
            self.plans_manager,
            self.configuration_manager,
            self.dataset_json,
        )
        return data, properties

    def _held_out_aux_items(self):
        """Yield ``(image_chw, targets)`` per held-out case for the aux scorer.

        The held-out images live under the raw dataset's test-set folders and were
        never preprocessed into the training set, so each is run through the
        configuration's preprocessor here and its sidecar moved onto that grid.
        """
        items = held_out_aux_items(
            self._raw_dataset_dir(),
            file_ending=self.dataset_json["file_ending"],
            preprocess_case=self._preprocess_raw_case,
            transpose_forward=self.plans_manager.transpose_forward,
            target_spacing=self.configuration_manager.spacing,
            resampling_fn_seg=self.configuration_manager.resampling_fn_seg,
        )
        self._held_out_case_ids = []
        for case_id, image_chw, targets in items:
            self._held_out_case_ids.append(case_id)
            yield self._withhold_planes(image_chw), targets

    def _whole_image_aux_items(self, case_keys):
        """Yield ``(image_chw, targets)`` per checkpoint-selection case.

        Each case's instance masks are resampled onto its preprocessed grid and the
        head targets re-derived at identity over the whole image, paired with the
        whole preprocessed image. These are nnU-Net's validation-fold cases, the
        checkpoint-selection set drawn from the training slides, not the fold's
        held-out images.

        Checkpoint selection scores against the base records a person checked, the
        rule the held-out panel follows: a model's predicted basal points supervise
        the training batches, but nobody confirmed them, so they are not scored as
        truth here. A cilium whose only base record is a predicted point is not
        scored.
        """
        for case_id in case_keys:
            data, _seg, _seg_prev, properties = self._data_val.load_case(case_id)
            raw = read_aux_target_sidecar(self._aux_sidecar_dir(), case_id)
            sources = preprocessed_aux_sources(
                cilium_instances_native=raw.cilium_instances,
                nucleus_instances_native=raw.nucleus_instances,
                basal_records=person_checked_basal_records(raw.basal_records),
                parent_links=raw.parent_links,
                properties=properties,
                transpose_forward=self.plans_manager.transpose_forward,
                target_spatial_shape=data.shape[1:],
                target_spacing=self.configuration_manager.spacing,
                resampling_fn_seg=self.configuration_manager.resampling_fn_seg,
            )
            targets = rederive_aux_targets(
                cilium_instances=sources.cilium_instances,
                nucleus_instances=sources.nucleus_instances,
                base_points=sources.base_points,
                transform="identity",
                pixel_size_um=sources.pixel_size_um,
            )
            image_chw = np.ascontiguousarray(data[:, 0])  # drop the singleton Z axis
            yield self._withhold_planes(image_chw), targets

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Whole-image auxiliary scoring in place of nnU-Net's seg-only predictor.

        Before scoring, the network's gradients are dropped and the optimizer
        state is cleared (the final checkpoint is already on disk). Two YAML
        panels are written into the output folder, overwriting any earlier ones.

        Returns
        -------
        dict
            The held-out panel; an empty dict when
            ``CILIASCOPE_SKIP_ACTUAL_VALIDATION`` is set, or when ``fold`` is
            ``"all"`` and the raw dataset has no ``imagesTs`` folder (nothing is
            written then).

        Notes
        -----
        nnU-Net's built-in final validation runs a sliding-window predictor that
        expects a segmentation tensor, but the multi-head network returns a dict of
        outputs. The model is instead scored whole-image against the
        conditioned scorer, which produces the base-side panel beside the whole-image
        segmentation and instance metrics.

        ``auxiliary_head_panel.yaml`` is scored on the fold's held-out images
        (nnU-Net's test-set folders of the raw dataset), preprocessed from raw
        exactly as inference would; it is the held-out number, and it lists the
        case ids it was scored on under ``held_out_case_ids``.
        ``auxiliary_head_panel_selection.yaml`` is scored on nnU-Net's validation
        fold, the checkpoint-selection set drawn from the training slides, and is
        kept only so the two can be compared; it is not a held-out measurement
        and must never be reported as one.
        """
        if getattr(self, "skip_actual_validation", False):
            self.print_to_log_file(
                f"{CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV}=1 set; skipping post-training "
                "whole-image auxiliary-head validation."
            )
            return {}
        if str(self.fold) == "all" and not os.path.isdir(
            join(self._raw_dataset_dir(), "imagesTs")
        ):
            self.print_to_log_file(
                "fold='all' full-corpus training has no held-out imagesTs split; "
                "skipping held-out auxiliary-head panel scoring."
            )
            return {}
        network = _unwrap_network(self.network)
        # Training is over and its final checkpoint is on disk, so the gradients
        # and optimizer state the run accumulated are released before any whole
        # image is forwarded: at the corpus's largest field the forward needs
        # several gigabytes on its own, and the panel must fit beside the weights,
        # not beside the whole training footprint.
        network.zero_grad(set_to_none=True)
        if self.optimizer is not None:
            self.optimizer.state.clear()
        empty_cache(self.device)
        was_training = network.training
        network.eval()
        try:
            forward_settings = trainer_forward_settings(self)
            held_out_panel = score_multihead_whole_image(
                network,
                self._held_out_aux_items(),
                measurement_panel=None,
                **forward_settings,
            )
            _tr_keys, val_keys = self.do_split()
            self._data_val = self.dataset_class(
                self.preprocessed_dataset_folder,
                val_keys,
                folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
            )
            selection_panel = score_multihead_whole_image(
                network,
                self._whole_image_aux_items(val_keys),
                measurement_panel=None,
                **forward_settings,
            )
        finally:
            if was_training:
                network.train()

        # The panel names the cases it was scored on, so a reader can verify the
        # set against the fold's held-out ids: a panel scored on any other set is
        # not a held-out measurement, whatever its numbers say.
        held_out_record = {str(k): _as_native(v) for k, v in held_out_panel.items()}
        held_out_record["held_out_case_ids"] = sorted(self._held_out_case_ids)
        output_path = join(self.output_folder, "auxiliary_head_panel.yaml")
        write_yaml(output_path, held_out_record)
        selection_path = join(self.output_folder, "auxiliary_head_panel_selection.yaml")
        write_yaml(
            selection_path, {str(k): _as_native(v) for k, v in selection_panel.items()}
        )
        self.print_to_log_file(
            f"auxiliary-head whole-image panel ({self.head_selection}) on the held-out "
            f"images written to {output_path}; the checkpoint-selection panel "
            f"written to {selection_path}"
        )
        return held_out_panel


def _as_native(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


class nnUNetTrainerAuxHeads_1epoch(nnUNetTrainerAuxHeads):
    """One-epoch multi-head trainer for an end-to-end check of the training path.

    Extends :class:`nnUNetTrainerAuxHeads` (same network, compound objective,
    dataloader, whole-image scoring and environment variables, including
    ``CILIASCOPE_AUX_HEADS``) and changes only the schedule, set after the
    parent constructor: ``num_epochs = 1`` (overriding
    ``CILIASCOPE_MAX_EPOCHS``), 1000 training iterations and 2 validation
    iterations per epoch. It proves the train -> whole-image-score path on one
    GPU node and is not meant to produce a usable model.

    The one epoch is a thousand iterations: fewer leaves the network at
    chance, and a chance-level network floods the benchmark scorer with tens
    of thousands of spurious instances that a trained model never produces, so
    the scoring stage would rehearse a cost the real run does not pay.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 1000
        self.num_val_iterations_per_epoch = 2


class nnUNetTrainerRestrictedAug(nnUNetTrainerSeeded):
    """Segmentation-only network trained under dihedral augmentation.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    and changes only the data loading: :class:`~ciliascope.training.nnunet.loaders.dihedral.nnUNetDataLoaderDihedral`
    replaces nnU-Net's pipeline, so each training patch takes one random element
    of the dihedral group D4 followed by nnU-Net's photometric steps on the
    fluorescence channels only, with no continuous rotation, scaling or
    nnU-Net mirroring; validation patches are unaugmented. For 2D patches the
    checkpoint declares both in-plane axes for inference mirroring. Network,
    Dice+CE deep-supervised loss, schedule, training and validation steps, and
    environment variables are the base's.

    It is the segmentation-only counterpart of :class:`nnUNetTrainerAuxHeads`:
    a comparison of the multi-head model's segmentation against a model trained
    under nnU-Net's full continuous augmentation would confound the effect of
    the heads with the difference in augmentation. The match is exact when the
    multi-head model runs with ``CILIASCOPE_AUX_SPATIAL_AUG`` set false (dihedral
    and photometric only); with its default continuous rotation and scaling
    the multi-head model's augmentation is stronger than this trainer's.

    Raises
    ------
    NotImplementedError
        When building the loaders, if the dataset is trained on regions.
    """

    #: Training patches take a random element of the dihedral group D4, flips included.
    trains_on_dihedral_group = True

    def get_dataloaders(self):
        """Build dihedral-augmented training and unaugmented validation loaders."""
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        if self.label_manager.has_regions:
            raise NotImplementedError(
                "the restricted-augmentation control is defined for softmax label "
                "training, not region training"
            )

        patch_size = self.configuration_manager.patch_size
        if len(patch_size) == 2:
            # The dihedral flips make both axes valid views at prediction.
            self.inference_allowed_mirroring_axes = (0, 1)
        deep_supervision_scales = self._get_deep_supervision_scales()
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        # The dihedral transform is applied to the whole case before cropping, so the
        # crop is exactly the network patch size (no larger initial patch is needed as
        # it is for the continuous SpatialTransform). Training applies full D4 dihedral
        # plus channel-selective photometric augmentations; validation forces identity.
        tr_photometric = build_nnunet_photometric_transforms(
            channel_indices=fluorescence_channel_indices(
                self.dataset_json, self.num_input_channels
            )
        )
        dl_tr = nnUNetDataLoaderDihedral(
            dataset_tr,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=tr_photometric,
            probabilistic_oversampling=self.probabilistic_oversampling,
            deep_supervision_scales=deep_supervision_scales,
            dihedral_augment=True,
        )
        dl_val = nnUNetDataLoaderDihedral(
            dataset_val,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=None,
            probabilistic_oversampling=self.probabilistic_oversampling,
            deep_supervision_scales=deep_supervision_scales,
            dihedral_augment=False,
        )

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val


class nnUNetTrainerRestrictedAug_1epoch(nnUNetTrainerRestrictedAug):
    """One-epoch restricted-augmentation trainer for an end-to-end check of the training path.

    Extends :class:`nnUNetTrainerRestrictedAug` (same network, Dice+CE loss and
    dihedral augmentation) and changes only the schedule, set after the parent
    constructor: ``num_epochs = 1`` (overriding ``CILIASCOPE_MAX_EPOCHS``),
    1000 training iterations and 2 validation iterations per epoch. It proves
    the segmentation-only dihedral dataloader on one GPU node and is not meant
    to produce a usable model.

    The one epoch is a thousand iterations: fewer leaves the network at
    chance, and a chance-level network floods the benchmark scorer with tens
    of thousands of spurious instances that a trained model never produces, so
    the scoring stage would rehearse a cost the real run does not pay.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 1000
        self.num_val_iterations_per_epoch = 2
