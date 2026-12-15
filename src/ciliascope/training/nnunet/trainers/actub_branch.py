"""nnU-Net trainer classes for the frozen-parent 3-slot acetylated-tubulin branch architecture.

These classes exist so that AcTubBranchNet checkpoints reload through stock
``nnunetv2.inference.predict_from_raw_data.nnUNetPredictor`` via CiliaSCOPE's
``ext_trainers`` discovery directory: nnU-Net rebuilds the network from the
checkpoint's trainer name. They cannot train; training such a checkpoint
loads the frozen parent weights through ``AcTubBranchNet.load_parent_weights``
and optimises only the AcTub branch, outside ``nnUNetv2_train``.
"""

from __future__ import annotations

from ciliascope.training.nnunet.actub_branch_network import (
    LOCAL_CONTRAST_VAR_FLOOR,
    build_actub_branch_network,
)
from ciliascope.training.nnunet.trainers.auxiliary import nnUNetTrainerAuxHeads
from ciliascope.training.nnunet.trainers.seeded_base import CILIASCOPE_TRAINING_SEED_ENV


class nnUNetTrainerAcTubBranch(nnUNetTrainerAuxHeads):
    """Reloadable nnU-Net trainer for AcTubBranchNet (standard 2-channel AcTub stem).

    Extends :class:`~ciliascope.training.nnunet.trainers.auxiliary.nnUNetTrainerAuxHeads`
    (so construction reads that trainer's environment variables, including the
    required ``CILIASCOPE_AUX_HEADS``) and changes the network to
    :func:`~ciliascope.training.nnunet.actub_branch_network.build_actub_branch_network`
    over ``[DAPI, ARL13B, AcTub]`` input. Training through it is refused.

    Attributes
    ----------
    USE_LOCAL_CONTRAST : bool
        Whether the AcTub stem reads the local-contrast front end (False here).
    LOCAL_CONTRAST_VAR_FLOOR : float
        The front end's variance floor (1.0).
    """

    USE_LOCAL_CONTRAST: bool = False
    LOCAL_CONTRAST_VAR_FLOOR: float = LOCAL_CONTRAST_VAR_FLOOR

    def on_train_start(self) -> None:
        """Refuse to train.

        Raises
        ------
        RuntimeError
            Always: for a missing ``CILIASCOPE_TRAINING_SEED`` first, otherwise
            because this trainer only reloads checkpoints.
        """
        if self.training_seed is None:
            raise RuntimeError(
                f"{CILIASCOPE_TRAINING_SEED_ENV} is not set; a CiliaSCOPE training run takes its seed from it"
            )
        raise RuntimeError(
            f"{type(self).__name__} is an inference-reload trainer for frozen-parent "
            "AcTubBranchNet checkpoints and cannot be trained directly through "
            "nnUNetv2_train (training must load the frozen parent weights via "
            "AcTubBranchNet.load_parent_weights and optimize only the AcTub branch)."
        )

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager,
        configuration_manager,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision: bool = True,
    ):
        """Build AcTubBranchNet with this class's local-contrast settings."""
        return build_actub_branch_network(
            plans_manager,
            configuration_manager,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
            use_local_contrast=cls.USE_LOCAL_CONTRAST,
            local_contrast_var_floor=cls.LOCAL_CONTRAST_VAR_FLOOR,
        )


class nnUNetTrainerAcTubBranchLC(nnUNetTrainerAcTubBranch):
    """Reloadable nnU-Net trainer for AcTubBranchNet with the local-contrast front-end.

    Extends :class:`nnUNetTrainerAcTubBranch` and changes only
    ``USE_LOCAL_CONTRAST`` to True (a 4-channel AcTub stem reading DAPI, AcTub,
    local z-score and asinh AcTub). The front end's kernel and variance floor are
    not stored in the checkpoint, so they are fixed for this class name.
    """

    USE_LOCAL_CONTRAST: bool = True
    LOCAL_CONTRAST_VAR_FLOOR: float = LOCAL_CONTRAST_VAR_FLOOR
