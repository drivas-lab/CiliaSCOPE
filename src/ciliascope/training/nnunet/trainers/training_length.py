"""The seeded base trainer with a fixed epoch count, as nnU-Net's own fixed-length trainers have.

nnU-Net 2.8.0 ships ``nnUNetTrainer_500epochs``, ``nnUNetTrainer_1epoch`` and
others, each upstream's base trainer with ``num_epochs`` set after its
constructor. On stock nnU-Net those train unseeded and save no random state to
resume from, so CiliaSCOPE trains these seeded equivalents in their place. Each
sets its count after the seeded base's constructor has applied
``CILIASCOPE_MAX_EPOCHS``, so the fixed count overrides that variable, exactly
as the fixed-length upstream trainers override the base's 1000.

``nnUNetTrainerSeeded_500epochs`` is the schedule the distributed cilium model
was trained with; ``nnUNetTrainerSeeded_1epoch`` is the short form that
exercises a whole training path in minutes.
"""

from __future__ import annotations

import torch

from ciliascope.training.nnunet.trainers.seeded_base import nnUNetTrainerSeeded


class nnUNetTrainerSeeded_500epochs(nnUNetTrainerSeeded):
    """The seeded base trainer for exactly 500 epochs.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    and changes only ``num_epochs``, set to 500 after the base constructor, so
    ``CILIASCOPE_MAX_EPOCHS`` is overridden. The base's other environment
    variables apply unchanged.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 500


class nnUNetTrainerSeeded_1epoch(nnUNetTrainerSeeded):
    """The seeded base trainer for exactly one epoch.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetTrainerSeeded`
    and changes only ``num_epochs``, set to 1 after the base constructor, so
    ``CILIASCOPE_MAX_EPOCHS`` is overridden. The base's other environment
    variables apply unchanged.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
