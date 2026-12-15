"""The trainers behind the plugin's Train tab and the ``train`` verb.

``nnUNetTrainerCiliaScope`` trains a new model for exactly the stated number of
epochs, with a stated linear warmup to a stated peak learning rate and nnU-Net's
poly decay afterwards. ``nnUNetTrainerCiliaScopeFineTune`` does the same starting
from a trained model's weights. Both derive from the seeded base, so the run's
seed, worker seeding and resumable random state are the base's.
"""

import torch
from torch._dynamo import OptimizedModule

from ciliascope.training.nnunet.checkpoint_reading import load_checkpoint_weights_only
from ciliascope.training.nnunet.trainers.schedule import (
    FINETUNE_FROM_ENV,
    FINETUNE_HEADS_ENV,
    MAX_EPOCHS_ENV,
    PEAK_LR_ENV,
    SAVE_EVERY_ENV,
    WARMUP_EPOCHS_ENV,
    WarmupPolyLR,
    required_epoch_count,
    required_finetune_source,
    required_head_policy,
    required_peak_lr,
    required_save_every,
    required_warmup_epochs,
    transfer_pretrained_weights,
)
from ciliascope.training.nnunet.trainers.seeded_base import nnUNetTrainerSeeded
from ciliascope.training.nnunet.trainers.settings_record import ResolvedSetting, variable_setting


class nnUNetTrainerCiliaScope(nnUNetTrainerSeeded):
    """nnU-Net training for exactly the stated epochs with a stated warmup and peak rate.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    (seed, worker seeding, resumable random state). Loss, network and
    augmentation are the base's. What changes is the schedule: SGD (Nesterov,
    momentum 0.99, the base's weight decay) at a learning rate from
    :class:`~ciliascope.training.nnunet.trainers.schedule.WarmupPolyLR`, a
    linear warmup to the peak followed by nnU-Net's poly decay.

    Environment variables, all required (no default):

    ``CILIASCOPE_MAX_EPOCHS``
        Epoch count, at least 1.
    ``CILIASCOPE_PEAK_LR``
        Peak learning rate, positive.
    ``CILIASCOPE_WARMUP_EPOCHS``
        Warmup epochs, at least 0 and fewer than the epoch count.
    ``CILIASCOPE_SAVE_EVERY``
        Epochs between ``checkpoint_latest`` writes, at least 1.

    Attributes
    ----------
    warmup_epochs : int
        The stated warmup length.

    Raises
    ------
    RuntimeError
        At construction, if a variable is missing or malformed or the warmup
        does not end before the last epoch; at the start of training, if
        ``num_epochs`` no longer equals ``CILIASCOPE_MAX_EPOCHS``.

    Notes
    -----
    The settings are applied after every parent default, and the epoch count is
    checked again when training starts, so no parent class can change the run
    length a run records. nnU-Net writes ``checkpoint_latest`` every
    ``save_every`` epochs and a stopped run resumes from the last one, so the
    run states how many epochs a stop may cost.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = required_epoch_count()
        self.initial_lr = required_peak_lr()
        self.warmup_epochs = required_warmup_epochs()
        self.save_every = required_save_every()
        if self.warmup_epochs >= self.num_epochs:
            raise RuntimeError(
                f"warmup of {self.warmup_epochs} epochs must end before the last of {self.num_epochs} epochs"
            )

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The base's settings, with the stated epoch count, peak rate, warmup and checkpoint interval."""
        return {
            **super().trainer_settings(),
            "epoch_count": variable_setting(self.num_epochs, MAX_EPOCHS_ENV),
            "peak_learning_rate": variable_setting(float(self.initial_lr), PEAK_LR_ENV),
            "learning_rate_warmup_epochs": variable_setting(self.warmup_epochs, WARMUP_EPOCHS_ENV),
            "checkpoint_interval_epochs": variable_setting(self.save_every, SAVE_EVERY_ENV),
        }

    def configure_optimizers(self):
        """Return upstream's SGD optimizer with :class:`WarmupPolyLR` in place of the poly scheduler."""
        optimizer = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        scheduler = WarmupPolyLR(optimizer, peak_lr=self.initial_lr, warmup_epochs=self.warmup_epochs,
                                 total_epochs=self.num_epochs)
        return optimizer, scheduler

    def on_train_start(self):
        """Check the epoch count against the environment again, then log the schedule."""
        if self.num_epochs != required_epoch_count():
            raise RuntimeError(
                f"trainer would run {self.num_epochs} epochs but the run states {required_epoch_count()}"
            )
        super().on_train_start()
        self.print_to_log_file(
            f"CiliaSCOPE schedule: {self.num_epochs} epochs, peak learning rate {self.initial_lr}, "
            f"warmup {self.warmup_epochs} epochs, checkpoint every {self.save_every} epochs"
        )


class nnUNetTrainerCiliaScopeFineTune(nnUNetTrainerCiliaScope):
    """Starts from a trained model's weights, keeping or reinitialising its segmentation heads.

    Extends :class:`nnUNetTrainerCiliaScope` with the same schedule and
    variables, plus two required ones:

    ``CILIASCOPE_FINETUNE_FROM``
        Path of the base model's checkpoint file; it must exist.
    ``CILIASCOPE_FINETUNE_HEADS``
        ``transfer`` keeps the base model's segmentation heads;
        ``reinitialize`` keeps the new network's freshly initialised heads.

    The base checkpoint must have the same network layout as this run's plans,
    which the fine-tune path guarantees by training on the base model's own
    plans. On a resumed run the latest checkpoint is loaded over these weights.

    Attributes
    ----------
    finetune_source : str
        The base checkpoint path.
    finetune_heads : str
        The head policy.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.finetune_source = required_finetune_source()
        self.finetune_heads = required_head_policy()

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """The schedule trainer's settings, with the base checkpoint and the head policy."""
        return {
            **super().trainer_settings(),
            "finetune_checkpoint": variable_setting(self.finetune_source, FINETUNE_FROM_ENV),
            "finetune_segmentation_heads": variable_setting(self.finetune_heads, FINETUNE_HEADS_ENV),
        }

    def initialize(self):
        """Build the network as the base does, then load the base model's weights into it.

        Raises
        ------
        ValueError
            From :func:`transfer_pretrained_weights`, if the base checkpoint's
            layout does not match this run's network.
        """
        was_initialized = self.was_initialized
        super().initialize()
        if was_initialized:
            return
        module = self.network.module if self.is_ddp else self.network
        if isinstance(module, OptimizedModule):
            module = module._orig_mod
        # The source is often a downloaded pack, so it is read weights-only.
        checkpoint = load_checkpoint_weights_only(self.finetune_source, mmap=False)
        merged, taken = transfer_pretrained_weights(module.state_dict(), checkpoint["network_weights"],
                                                    heads=self.finetune_heads)
        module.load_state_dict(merged)
        self.print_to_log_file(
            f"Fine-tuning from {self.finetune_source}: {len(taken)} of {len(merged)} weights taken, "
            f"segmentation heads {self.finetune_heads}"
        )
