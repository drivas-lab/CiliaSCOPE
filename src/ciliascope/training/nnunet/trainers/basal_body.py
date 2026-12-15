"""The privileged-basal-body trainers: masked input and offline-logit distillation.

These trainers show the model the pericentrin plane -- which marks the cilium
base -- during training but withhold it at inference, so the model learns to call
the base from the ordinary channels alone. Two mechanisms do this, both built on
the auxiliary-head trainer (its base head is the endpoint-side classifier the
effect is measured on). Each mechanism has two forms, each trained by its own
trainer, and a trainer's name always means one form: the form is a class
attribute every trainer states, never a default.

Masked input. A multi-head network trained on the three-channel
``(dapi, arl13b, pericentrin)`` export, with the pericentrin plane withheld from a
fraction of training samples on a pinned schedule and from every image at
validation and inference, so the inference contract is two-channel-equivalent. It
changes the auxiliary-head trainer in two places: the dataloaders are the
masked-pericentrin loader (the training loader withholds the plane per sample at
the policy's rate, the validation loader withholds it entirely), and whole-image
scoring withholds the plane too, so the base-side panel reflects the
two-channel-equivalent contract.

* ``nnUNetTrainerPericentrinMaskedInput``: three network input channels, the plane
  withheld at probability 0.25 and filled with zero (:data:`ZERO_FILL_POLICY`).
* ``nnUNetTrainerPericentrinMaskedInputPresence``: four network input channels, the
  plane withheld at probability 0.60 and filled with its dark-background level, and a
  binary ``pericentrin_present`` channel appended after the exported three
  (:data:`DARK_FILL_PRESENCE_POLICY`). The fourth channel exists only inside the
  trainer, its loaders and its withholding hook; the exported dataset is three
  channels for both trainers.

An environment override of the withholding rate (``CILIASCOPE_PERICENTRIN_DROPOUT``)
exists only so a short check run can pin a known rate. The policy is written
beside the checkpoints as provenance.

Distillation. A genuine two-channel student trained to match a three-channel
teacher that saw the pericentrin plane. The teacher's segmentation and base-head
logits are precomputed offline into a per-case store; the student imitates them, at
a temperature and weight recorded as provenance, on top of its ordinary supervised
loss (the auxiliary-head trainer's compound loss: nnU-Net's deep-supervised
Dice+CE plus the weighted auxiliary-head losses). The dataloaders carry the
teacher's logits and an in-field mask as extra input channels, so they ride the
student's augmentation and crop aligned with the input; the trainer splits them
back off before the two-channel network forward. The objective adds the
weighted distillation total to the supervised loss. At zero weight, only
the supervised loss contributes.

* ``nnUNetTrainerPericentrinDistillStudent``: the segmentation KL plus the dense
  per-pixel binary KL on the base heatmap, summed one to one, each averaged over the
  in-field pixels of the patch, so the student imitates the teacher's whole base map
  including cilia without a reviewed base.
* ``nnUNetTrainerPericentrinEndpointDistillStudent``: the segmentation KL plus the
  pairwise endpoint softmax KL over cilia with a labelled base end, weighted by the
  supervised base-head weight.

The teacher-logit store (``CILIASCOPE_TEACHER_LOGITS``, required), the
distillation weight (``CILIASCOPE_KD_WEIGHT``, default 1.0) and the temperature
(``CILIASCOPE_KD_TEMPERATURE``, default 2.0) come from the environment and are
written beside the checkpoints as provenance. Whole-image base-side scoring is
inherited unchanged: the student is scored on its own two-channel input, so no
teacher logits are needed there.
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

from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context

from ciliascope.io.yaml_files import write_yaml
from ciliascope.training.nnunet.distillation_student import (
    combine_student_loss,
    split_student_batch,
)
from ciliascope.training.nnunet.loaders.distill_student import nnUNetDataLoaderDistillStudent
from ciliascope.training.nnunet.loaders.masked_basal_body import nnUNetDataLoaderMaskedPericentrin
from ciliascope.training.nnunet.pericentrin_masking import (
    DARK_FILL_PRESENCE_POLICY,
    PERICENTRIN_CHANNEL_INDEX,
    ZERO_FILL_POLICY,
    PericentrinMaskingPolicy,
    pericentrin_masking_provenance,
    withhold_pericentrin_from_image,
)
from ciliascope.training.nnunet.trainers.auxiliary import nnUNetTrainerAuxHeads
from ciliascope.training.nnunet.trainers.seeded_base import resolve_float_env
from ciliascope.training.nnunet.trainers.settings_record import (
    ResolvedSetting,
    fixed_setting,
    variable_setting,
)
from ciliascope.training.objectives.distillation_loss import (
    BASE_DISTILLATION_FORMS,
    DEFAULT_DISTILLATION_TEMPERATURE,
    DEFAULT_DISTILLATION_WEIGHT,
    DENSE_BASE_DISTILLATION,
    ENDPOINT_BASE_DISTILLATION,
    distillation_provenance,
    knowledge_distillation_loss,
)


#: Optional override for the policy's withholding rate, in [0, 1]. Present so a short
#: check run can pin a known probability and check the empirical rate; unset uses the
#: policy's rate.
PERICENTRIN_DROPOUT_ENV = "CILIASCOPE_PERICENTRIN_DROPOUT"


def _resolve_dropout_probability(policy_rate: float) -> float:
    return resolve_float_env(PERICENTRIN_DROPOUT_ENV, float(policy_rate), at_most=1.0)


class nnUNetTrainerPericentrinMaskedInput(nnUNetTrainerAuxHeads):
    """Masked input on three channels: the pericentrin plane withheld at 0.25, zero-filled.

    Extends :class:`~ciliascope.training.nnunet.trainers.auxiliary.nnUNetTrainerAuxHeads`
    (network, compound loss, augmentation, schedule and environment variables
    are its). The network reads the three exported channels. During training each
    sample's pericentrin plane is replaced by zero (in normalised space) with
    probability 0.25; at validation, whole-image scoring and inference it is
    zero for every image, so the network runs on a two-channel delivery. What
    changes: the loaders are
    :class:`~ciliascope.training.nnunet.loaders.masked_basal_body.nnUNetDataLoaderMaskedPericentrin`,
    whole-image scoring withholds the plane (:meth:`_withhold_planes`), and the
    final validation first writes ``pericentrin_channel_policy.yaml`` into the
    output folder.

    Environment variable (beyond the auxiliary-head trainer's):
    ``CILIASCOPE_PERICENTRIN_DROPOUT`` replaces the policy's withholding rate.

    Attributes
    ----------
    pericentrin_masking : PericentrinMaskingPolicy
        Class attribute: the policy this trainer trains (:data:`ZERO_FILL_POLICY`).
    pericentrin_policy : PericentrinMaskingPolicy
        The policy with the rate actually used.

    Raises
    ------
    TypeError
        At construction, if ``pericentrin_masking`` is not a policy.
    ValueError
        At construction, if ``CILIASCOPE_PERICENTRIN_DROPOUT`` is not a number.
    RuntimeError
        At construction, if it is outside [0, 1].
    """

    #: How this trainer withholds the pericentrin plane; every masked-input trainer
    #: states its own.
    pericentrin_masking: PericentrinMaskingPolicy = ZERO_FILL_POLICY

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        super().__init__(plans, configuration, fold, dataset_json, device)
        policy = type(self).pericentrin_masking
        if not isinstance(policy, PericentrinMaskingPolicy):
            raise TypeError(
                f"{type(self).__name__}.pericentrin_masking must be a "
                f"PericentrinMaskingPolicy, got {type(policy).__name__}"
            )
        self.pericentrin_policy = policy.with_withholding_probability(
            _resolve_dropout_probability(policy.withholding_probability)
        )
        self.pericentrin_dropout_probability = self.pericentrin_policy.withholding_probability

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The auxiliary-head trainer's settings, with the withholding policy actually used."""
        policy = self.pericentrin_policy
        return {
            **super().trainer_settings(),
            "pericentrin_withholding_probability": variable_setting(
                float(policy.withholding_probability), PERICENTRIN_DROPOUT_ENV
            ),
            "pericentrin_absent_fill": fixed_setting(str(policy.absent_fill)),
            "pericentrin_presence_channel": fixed_setting(bool(policy.presence_channel)),
        }

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager,
        configuration_manager,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision: bool = True,
    ):
        """Build the multi-head network with one more input channel under a presence-channel policy."""
        # num_input_channels is the exported dataset's count (three). A policy with a
        # presence channel appends it after the exported channels in its loaders and
        # its withholding hook, so its network reads one more.
        extra = 1 if cls.pericentrin_masking.presence_channel else 0
        return nnUNetTrainerAuxHeads.build_network_architecture(
            plans_manager,
            configuration_manager,
            int(num_input_channels) + extra,
            num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
        )

    def get_dataloaders(self):
        """Build the masked-pericentrin loaders: per-sample withholding in training, full at validation."""
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        aux_kwargs = self._aux_loader_kwargs(dataset_tr, dataset_val, deep_supervision_scales)
        dl_tr = nnUNetDataLoaderMaskedPericentrin(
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
            # The auxiliary-head trainer's continuous rotation and scaling, so this
            # model differs from that one only in how it sees pericentrin.
            spatial_augment=self.spatial_augment,
            pericentrin_mode="dropout",
            pericentrin_policy=self.pericentrin_policy,
            **aux_kwargs,
        )
        dl_val = nnUNetDataLoaderMaskedPericentrin(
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
            pericentrin_mode="withhold",
            pericentrin_policy=self.pericentrin_policy,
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

    def _withhold_planes(self, image_chw):
        """Withhold the privileged plane of one image before scoring, under this trainer's policy.

        The plane is given the same fill the training-time withholding writes (and,
        under a policy with a presence channel, the ``pericentrin_present`` plane is
        appended or set to zero), so the held-out and selection-set panels and the
        off-slide evaluation measure base-calling from the ordinary channels rather
        than a direct read of the centrosome-marker channel.
        """
        return withhold_pericentrin_from_image(
            np.ascontiguousarray(image_chw, dtype=np.float32),
            policy=self.pericentrin_policy,
            channel_index=PERICENTRIN_CHANNEL_INDEX,
        )

    def network_input_channel_count(self) -> int:
        """The exported channels, plus the ``pericentrin_present`` plane under a policy that appends one."""
        extra = 1 if self.pericentrin_policy.presence_channel else 0
        return len(self.dataset_json["channel_names"]) + extra

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Write ``pericentrin_channel_policy.yaml`` (overwriting it), then score as the parent does."""
        self._write_pericentrin_provenance()
        return super().perform_actual_validation(save_probabilities=save_probabilities)

    def _write_pericentrin_provenance(self) -> None:
        record = dict(pericentrin_masking_provenance(self.pericentrin_policy))
        output_path = join(self.output_folder, "pericentrin_channel_policy.yaml")
        write_yaml(output_path, record)
        self.print_to_log_file(
            "pericentrin masked-input policy "
            f"(dropout p={self.pericentrin_dropout_probability}) written to {output_path}"
        )


class nnUNetTrainerPericentrinMaskedInput_1epoch(nnUNetTrainerPericentrinMaskedInput):
    """One-epoch masked-input trainer for an end-to-end check of the training path.

    Extends :class:`nnUNetTrainerPericentrinMaskedInput` (same network,
    withholding policy, scoring and environment variables) and changes only the
    schedule, set after the parent constructor: ``num_epochs = 1`` (overriding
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


class nnUNetTrainerPericentrinMaskedInputPresence(nnUNetTrainerPericentrinMaskedInput):
    """Masked input on four channels: dark-background fill at 0.60 and a presence channel.

    Extends :class:`nnUNetTrainerPericentrinMaskedInput` and changes only the
    policy (:data:`DARK_FILL_PRESENCE_POLICY`); the network is built with one
    more input channel than the export carries. The network reads the three
    exported channels plus a binary
    ``pericentrin_present`` channel appended after them (``1.0`` where the plane is
    kept, ``0.0`` where it is withheld), which the photometric augmentations leave
    untouched. During training each sample's pericentrin plane is withheld with
    probability 0.60 and filled with its 1st percentile in normalised space (``-1.0``
    when the plane is absent or constant); at validation, whole-image scoring and
    inference every image is withheld that way with the presence channel at zero.
    """

    pericentrin_masking: PericentrinMaskingPolicy = DARK_FILL_PRESENCE_POLICY


class nnUNetTrainerPericentrinMaskedInputPresence_1epoch(
    nnUNetTrainerPericentrinMaskedInputPresence
):
    """One-epoch trainer of the four-channel masked-input variant, for an end-to-end check.

    Extends :class:`nnUNetTrainerPericentrinMaskedInputPresence` and changes
    only the schedule: ``num_epochs = 1`` (overriding ``CILIASCOPE_MAX_EPOCHS``),
    1000 training and 2 validation iterations per epoch, for the reason
    :class:`nnUNetTrainerPericentrinMaskedInput_1epoch` gives. Not meant to
    produce a usable model.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 1000
        self.num_val_iterations_per_epoch = 2


TEACHER_LOGIT_STORE_ENV = "CILIASCOPE_TEACHER_LOGITS"
KD_WEIGHT_ENV = "CILIASCOPE_KD_WEIGHT"
KD_TEMPERATURE_ENV = "CILIASCOPE_KD_TEMPERATURE"


def _resolve_positive_float(env_name: str, default: float) -> float:
    return resolve_float_env(env_name, default, positive=True)


def _resolve_nonnegative_float(env_name: str, default: float) -> float:
    return resolve_float_env(env_name, default)


class nnUNetTrainerPericentrinDistillStudent(nnUNetTrainerAuxHeads):
    """Distillation student with the dense per-pixel base term.

    Extends :class:`~ciliascope.training.nnunet.trainers.auxiliary.nnUNetTrainerAuxHeads`
    (network, supervised compound loss, augmentation, schedule, scoring and
    environment variables are its). The network reads the student's own input
    channels (the two-channel export); the loaders are
    :class:`~ciliascope.training.nnunet.loaders.distill_student.nnUNetDataLoaderDistillStudent`,
    and the training and validation steps split the teacher planes off the
    batch before the forward.

    The distillation total is the segmentation KL plus the binary KL between the
    teacher's and the student's temperature-softened base heatmaps, each averaged
    over the in-field pixels of the patch and summed one to one; the student's loss
    is its supervised loss plus the distillation weight (1.0 unless the environment
    sets another) times that total, at temperature 2.0 unless set. Every in-field
    pixel of the base map is matched, including cilia that carry no reviewed base.
    The final validation first writes ``distillation_policy.yaml`` into the
    output folder.

    Environment variables (beyond the auxiliary-head trainer's):

    ``CILIASCOPE_TEACHER_LOGITS``
        Required: the teacher-logit store directory for this fold.
    ``CILIASCOPE_KD_WEIGHT``
        Non-negative distillation weight; default 1.0.
    ``CILIASCOPE_KD_TEMPERATURE``
        Positive temperature; default 2.0.

    Attributes
    ----------
    base_distillation_form : str
        Class attribute: the base-term form (``"dense_per_pixel_binary_kl"``
        here); every student trainer states its own.

    Raises
    ------
    ValueError
        At construction, if ``base_distillation_form`` is unknown or a
        distillation variable is not a number.
    RuntimeError
        At construction, if the teacher store is unset or the weight or
        temperature is out of range.
    """

    #: The base-head distillation form this trainer trains; every student trainer
    #: states its own.
    base_distillation_form: str = DENSE_BASE_DISTILLATION

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        super().__init__(plans, configuration, fold, dataset_json, device)
        if type(self).base_distillation_form not in BASE_DISTILLATION_FORMS:
            raise ValueError(
                f"{type(self).__name__}.base_distillation_form must be one of "
                f"{list(BASE_DISTILLATION_FORMS)}, got {type(self).base_distillation_form!r}"
            )
        store = os.environ.get(TEACHER_LOGIT_STORE_ENV)
        if store is None or not store.strip():
            raise RuntimeError(
                f"{TEACHER_LOGIT_STORE_ENV} must name the teacher-logit store the "
                "student distils from; it has no default because the store is the "
                "teacher's precomputed output for this fold"
            )
        self.teacher_logit_store_dir = store.strip()
        self.kd_weight = _resolve_nonnegative_float(KD_WEIGHT_ENV, DEFAULT_DISTILLATION_WEIGHT)
        self.kd_temperature = _resolve_positive_float(
            KD_TEMPERATURE_ENV, DEFAULT_DISTILLATION_TEMPERATURE
        )

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The auxiliary-head trainer's settings, with the teacher store and the distillation terms."""
        return {
            **super().trainer_settings(),
            "teacher_logit_store": variable_setting(self.teacher_logit_store_dir, TEACHER_LOGIT_STORE_ENV),
            "distillation_weight": variable_setting(float(self.kd_weight), KD_WEIGHT_ENV),
            "distillation_temperature": variable_setting(float(self.kd_temperature), KD_TEMPERATURE_ENV),
            "base_distillation_form": fixed_setting(str(type(self).base_distillation_form)),
        }

    def _num_seg_classes(self) -> int:
        return self.label_manager.num_segmentation_heads

    def get_dataloaders(self):
        """Build the student loaders, which stack the teacher's logits behind the input planes."""
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        aux_kwargs = dict(
            self._aux_loader_kwargs(dataset_tr, dataset_val, deep_supervision_scales),
            teacher_logit_store_dir=self.teacher_logit_store_dir,
        )
        dl_tr = nnUNetDataLoaderDistillStudent(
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
            # The auxiliary-head trainer's continuous rotation and scaling, so the
            # student differs from that model only in the distillation term. The
            # teacher planes ride the same bilinear warp as the input.
            spatial_augment=self.spatial_augment,
            **aux_kwargs,
        )
        dl_val = nnUNetDataLoaderDistillStudent(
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

    def _split_batch(self, batch: dict):
        data = batch["data"].to(self.device, non_blocking=True)
        student_input, teacher_seg, teacher_base, teacher_valid_mask = split_student_batch(
            data, self.num_input_channels, self._num_seg_classes()
        )
        target = batch["target"]
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        aux = self._aux_to_device(batch["aux"])
        return student_input, teacher_seg, teacher_base, teacher_valid_mask, target, aux

    def _base_kd_weight(self) -> float | None:
        """The weight on the base distillation term.

        The supervised base-head weight under the endpoint form; None under the
        dense form, which sums one to one.
        """
        if type(self).base_distillation_form == ENDPOINT_BASE_DISTILLATION:
            return float(self.aux_task_weights.get("base", 0.0))
        return None

    def _distillation_terms(self, output, teacher_seg, teacher_base, teacher_valid_mask, aux):
        """The distillation terms of this trainer's form, as ``{"seg_kd", "base_kd", "total"}``."""
        form = type(self).base_distillation_form
        endpoint_inputs = {}
        if form == ENDPOINT_BASE_DISTILLATION:
            endpoint_inputs = dict(
                base_kd_weight=self._base_kd_weight(),
                cilium_instances=aux["cilium_instances"],
                base_endpoint_candidates=aux.get("base_endpoint_candidates"),
                base_endpoint_valid=aux.get("base_endpoint_valid"),
                endpoint_batch_idx=aux.get("base_endpoint_batch_idx"),
                endpoint_cilium_ids=aux.get("base_endpoint_cilium_ids"),
                endpoint_coords=aux.get("base_endpoint_coords"),
            )
        return knowledge_distillation_loss(
            output["seg"],
            teacher_seg.float(),
            output["base_heatmap"],
            teacher_base.float(),
            temperature=self.kd_temperature,
            base_form=form,
            valid_mask=teacher_valid_mask,
            **endpoint_inputs,
        )

    def _student_loss_terms(
        self, output, teacher_seg, teacher_base, teacher_valid_mask, target, aux, skel=None
    ):
        """The student's loss and the unweighted loss of each auxiliary head.

        The loss is the supervised compound loss plus the distillation weight times
        this trainer's distillation total; the head losses are the supervised ones,
        without distillation.
        """
        supervised, aux_losses = self._compound_loss_terms(output, target, aux, skel=skel)
        kd = self._distillation_terms(output, teacher_seg, teacher_base, teacher_valid_mask, aux)
        return combine_student_loss(supervised, kd["total"], self.kd_weight), aux_losses

    def _student_loss(
        self, output, teacher_seg, teacher_base, teacher_valid_mask, target, aux, skel=None
    ) -> torch.Tensor:
        return self._student_loss_terms(
            output, teacher_seg, teacher_base, teacher_valid_mask, target, aux, skel=skel
        )[0]

    def train_step(self, batch: dict) -> dict:
        """The parent's training step on the student loss, with the teacher planes split off the input."""
        student_input, teacher_seg, teacher_base, teacher_valid_mask, target, aux = (
            self._split_batch(batch)
        )
        skel = (
            self._skel_to_device(batch.get("skel"))
            if getattr(self, "use_skeleton_recall", False)
            else None
        )
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(student_input)
            loss, aux_losses = self._student_loss_terms(
                output, teacher_seg, teacher_base, teacher_valid_mask, target, aux, skel=skel
            )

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

    def validation_step(self, batch: dict) -> dict:
        """Student validation loss, and upstream's online Dice counts from the segmentation output alone."""
        student_input, teacher_seg, teacher_base, teacher_valid_mask, target, aux = (
            self._split_batch(batch)
        )
        skel = (
            self._skel_to_device(batch.get("skel"))
            if getattr(self, "use_skeleton_recall", False)
            else None
        )
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(student_input)
            loss = self._student_loss(
                output, teacher_seg, teacher_base, teacher_valid_mask, target, aux, skel=skel
            )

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

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Write ``distillation_policy.yaml`` (overwriting it), then score as the parent does."""
        self._write_distillation_provenance()
        return super().perform_actual_validation(save_probabilities=save_probabilities)

    def _write_distillation_provenance(self) -> None:
        record = dict(
            distillation_provenance(
                self.kd_temperature,
                self.kd_weight,
                base_form=type(self).base_distillation_form,
                base_kd_weight=self._base_kd_weight(),
            )
        )
        record["teacher_logit_store"] = self.teacher_logit_store_dir
        output_path = join(self.output_folder, "distillation_policy.yaml")
        write_yaml(output_path, record)
        self.print_to_log_file(
            f"distillation policy (weight={self.kd_weight}, T={self.kd_temperature}) "
            f"written to {output_path}"
        )


class nnUNetTrainerPericentrinDistillStudent_1epoch(nnUNetTrainerPericentrinDistillStudent):
    """One-epoch distillation-student trainer for an end-to-end check of the training path.

    Extends :class:`nnUNetTrainerPericentrinDistillStudent` (same network, dense
    distillation, supervision and environment variables) and changes only the
    schedule, set after the parent constructor: ``num_epochs = 1`` (overriding
    ``CILIASCOPE_MAX_EPOCHS``), 1000 training and 2 validation iterations per
    epoch. It proves the teacher-to-student hand-off and the train ->
    whole-image-score path on one GPU node and is not meant to produce a usable
    model.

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


class nnUNetTrainerPericentrinEndpointDistillStudent(nnUNetTrainerPericentrinDistillStudent):
    """Distillation student with the pairwise endpoint base term.

    Extends :class:`nnUNetTrainerPericentrinDistillStudent` and changes only
    ``base_distillation_form`` (``"pairwise_endpoint_softmax_kl"``). The
    distillation total is the in-field segmentation KL plus the supervised
    base-head weight times the pairwise endpoint softmax KL: the base map is pooled
    over a local neighbourhood at the two centreline endpoints of each cilium whose
    base end is labelled, and the teacher's and student's temperature-softened
    two-way softmax over those endpoints are compared. Cilia without a labelled base
    contribute nothing to the base term, and neither does the background.
    """

    base_distillation_form: str = ENDPOINT_BASE_DISTILLATION


class nnUNetTrainerPericentrinEndpointDistillStudent_1epoch(
    nnUNetTrainerPericentrinEndpointDistillStudent
):
    """One-epoch trainer of the endpoint-distillation student, for an end-to-end check.

    Extends :class:`nnUNetTrainerPericentrinEndpointDistillStudent` and changes
    only the schedule: ``num_epochs = 1`` (overriding ``CILIASCOPE_MAX_EPOCHS``),
    1000 training and 2 validation iterations per epoch, for the reason
    :class:`nnUNetTrainerPericentrinDistillStudent_1epoch` gives. Not meant to
    produce a usable model.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 1000
        self.num_val_iterations_per_epoch = 2
