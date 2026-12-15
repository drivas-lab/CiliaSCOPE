"""Delay the skeleton-recall term in the segmentation loss.

For epochs ``0 .. K-1``, the segmentation loss is Dice+CE. From epoch
``K``, the configured skeleton-recall weight applies. Both
``nnUNetTrainerSkeletonRecall`` and ``nnUNetTrainerAuxHeads`` with skeleton
recall enabled set this weight each epoch. Auxiliary-head losses remain
active during warmup.

Notes
-----
A topology term added from the first step cannot regularise a segmentation
that does not yet exist: at random initialisation the argmax is
salt-and-pepper. The scale of the problem was measured on the Topograph
regulariser, a second topology loss: a gradient-scale probe against a
converged baseline found its critical-region detector returning on the order
of 1e5 spurious components at initialisation and its gradient outweighing the
Dice+CE gradient by several thousand times (order ten once the prediction had
de-fragmented), so the network minimised the dominant term by collapsing to
all-background. The Topograph reference training loop never runs its term
from scratch either.

The trainers read ``K`` from ``CILIASCOPE_LOSS_WARMUP_EPOCHS``. The schedule
depends on the epoch number, including when a checkpoint supplies the
initial weights.

The default ``K`` comes from the same crossover measurement: the topology
noise regime clears within a single epoch and the term sits in its converged
band within about ten epochs, so a warmup of a few tens of epochs engages the
term on a coherent prediction with margin while leaving it active over the
great majority of a full-length run.
"""

from __future__ import annotations

import os
from typing import Mapping

WARMUP_EPOCHS_ENV = "CILIASCOPE_LOSS_WARMUP_EPOCHS"

# Crossover-measured default: the topology noise regime clears in ~1 epoch and the
# term is in its converged band by ~10; 25 epochs (5% of a 500-epoch run) clears
# both with margin and matches the reference's fixed-epoch warmup practice.
DEFAULT_WARMUP_EPOCHS = 25


def resolve_warmup_epochs(env: Mapping[str, str] | None = None) -> int:
    """Return the uniform warmup length ``K`` in epochs.

    Parameters
    ----------
    env : Mapping[str, str] | None
        Environment to read ``CILIASCOPE_LOSS_WARMUP_EPOCHS`` from; ``None``
        reads ``os.environ``.

    Returns
    -------
    int
        The parsed value when the variable is set and not blank, otherwise
        ``DEFAULT_WARMUP_EPOCHS``. Zero is accepted and engages the add-on
        term from the first epoch.

    Raises
    ------
    RuntimeError
        If the value does not parse as an integer, or is negative, so a
        malformed value never silently trains an unintended schedule.
    """
    source = os.environ if env is None else env
    raw = source.get(WARMUP_EPOCHS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_WARMUP_EPOCHS
    try:
        epochs = int(raw)
    except ValueError as err:
        raise RuntimeError(
            f"{WARMUP_EPOCHS_ENV} must be a non-negative integer number of epochs, "
            f"got {raw!r}"
        ) from err
    if epochs < 0:
        raise RuntimeError(
            f"{WARMUP_EPOCHS_ENV} must be non-negative; got {epochs}"
        )
    return epochs


def addon_weight_for_epoch(
    current_epoch: int, warmup_epochs: int, target_weight: float
) -> float:
    """Return the add-on term's active weight for ``current_epoch``.

    Parameters
    ----------
    current_epoch : int
        nnU-Net's zero-based ``self.current_epoch``.
    warmup_epochs : int
        Warmup length ``K`` from :func:`resolve_warmup_epochs`.
    target_weight : float
        Weight of the add-on term once it is engaged.

    Returns
    -------
    float
        ``0.0`` while ``current_epoch < warmup_epochs``, otherwise
        ``float(target_weight)``. Other loss weights are unaffected.
    """
    if current_epoch < warmup_epochs:
        return 0.0
    return float(target_weight)
