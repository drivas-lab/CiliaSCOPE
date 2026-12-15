"""Multi-head dataloader that withholds the pericentrin plane under a masking policy.

The masked-input pericentrin trainers use the auxiliary-head dataloader with
one addition: the pericentrin input plane (channel index 2 of the three-channel
``(dapi, arl13b, pericentrin)`` export) is withheld on a fixed schedule. During
training a fraction of samples have the plane withheld so the network learns not to
depend on it; at validation and inference the plane is withheld from every sample,
which is the two-channel-equivalent contract the model is evaluated under. Everything
else -- the dihedral and affine augmentation, the instance-mask resampling, the
in-frame target re-derivation -- is inherited unchanged from the auxiliary loader.

The withholding rate, the absent-plane fill, and whether a ``pericentrin_present``
channel is appended are the policy
(:class:`~ciliascope.training.nnunet.pericentrin_masking.PericentrinMaskingPolicy`),
which the loader requires rather than defaults; this loader applies it to each
assembled batch, after the photometric transforms. Training draws
a per-sample Bernoulli at the policy's rate from a worker-local generator (matching
the auxiliary loader's worker-distinct augmentation stream); validation withholds
every sample's plane.
"""

from __future__ import annotations

import numpy as np

from ciliascope.training.nnunet.trainers.seeded_base import draw_generator_seed
from ciliascope.training.nnunet.loaders.aux_heads import nnUNetDataLoaderAuxHeads

from ciliascope.training.nnunet.pericentrin_masking import (
    PERICENTRIN_CHANNEL_INDEX,
    PericentrinMaskingPolicy,
    apply_pericentrin_dropout,
    withhold_pericentrin_plane,
)

#: The two schedules the loader applies. ``dropout`` is the training schedule (a
#: per-sample Bernoulli at the policy's rate); ``withhold`` withholds every
#: sample's plane, the validation/inference contract.
PERICENTRIN_MODES: tuple[str, ...] = ("dropout", "withhold")


class nnUNetDataLoaderMaskedPericentrin(nnUNetDataLoaderAuxHeads):
    """The multi-head loader with the pericentrin plane withheld from each batch.

    Extends :class:`~ciliascope.training.nnunet.loaders.aux_heads.nnUNetDataLoaderAuxHeads`
    and takes its arguments, plus:

    Parameters
    ----------
    pericentrin_policy : PericentrinMaskingPolicy
        The withholding rate, fill and presence-channel rule; required.
    pericentrin_mode : str, optional
        ``"dropout"`` (training: per-sample Bernoulli at the policy's rate) or
        ``"withhold"`` (validation: every sample).
    pericentrin_seed : int or None, optional
        Seed of the withholding generator; ``None`` draws one from NumPy's
        global stream. Each augmentation worker reseeds it as it starts.

    Raises
    ------
    ValueError
        If ``pericentrin_mode`` is unknown.
    TypeError
        If ``pericentrin_policy`` is not a ``PericentrinMaskingPolicy``.
    """

    def __init__(
        self,
        *args,
        pericentrin_policy: PericentrinMaskingPolicy,
        pericentrin_mode: str = "dropout",
        pericentrin_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if pericentrin_mode not in PERICENTRIN_MODES:
            raise ValueError(
                f"pericentrin_mode must be one of {list(PERICENTRIN_MODES)}, "
                f"got {pericentrin_mode!r}"
            )
        if not isinstance(pericentrin_policy, PericentrinMaskingPolicy):
            raise TypeError(
                "pericentrin_policy must be a PericentrinMaskingPolicy, got "
                f"{type(pericentrin_policy).__name__}"
            )
        self._pericentrin_mode = pericentrin_mode
        self._pericentrin_policy = pericentrin_policy
        # Worker-local generator. Like the dihedral stream it is reseeded in each
        # augmentation worker rather than restored from a checkpointed state.
        self._pericentrin_rng = np.random.default_rng(
            draw_generator_seed() if pericentrin_seed is None else pericentrin_seed
        )

    def set_thread_id(self, thread_id):
        """Reseed the worker as the parent does, then give it its own withholding generator."""
        super().set_thread_id(thread_id)
        self._pericentrin_rng = np.random.default_rng(draw_generator_seed())

    def generate_train_batch(self):
        """Return the parent's batch with the pericentrin plane withheld under the policy.

        Under a presence-channel policy ``data`` gains a fourth channel.

        Raises
        ------
        RuntimeError
            If the batch has no pericentrin channel (fewer than three channels).
        """
        import torch

        batch = super().generate_train_batch()
        data = batch["data"]
        is_tensor = isinstance(data, torch.Tensor)
        data_np = data.numpy() if is_tensor else np.asarray(data)
        if data_np.shape[1] <= PERICENTRIN_CHANNEL_INDEX:
            raise RuntimeError(
                "the masked-input pericentrin arm requires the three-channel "
                f"(dapi, arl13b, pericentrin) export; got {data_np.shape[1]} channels"
            )
        if self._pericentrin_mode == "withhold":
            out_np = withhold_pericentrin_plane(
                data_np,
                policy=self._pericentrin_policy,
                channel_index=PERICENTRIN_CHANNEL_INDEX,
            )
        else:
            out_np, _mask = apply_pericentrin_dropout(
                data_np,
                rng=self._pericentrin_rng,
                policy=self._pericentrin_policy,
                channel_index=PERICENTRIN_CHANNEL_INDEX,
            )
        batch["data"] = torch.from_numpy(out_np) if is_tensor else out_np
        return batch
