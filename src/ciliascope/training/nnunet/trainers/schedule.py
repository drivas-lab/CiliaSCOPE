"""Settings, learning-rate schedule and weight transfer for the CiliaSCOPE trainers.

Every setting here is read from the environment of the training process, which
the CiliaSCOPE training runner composes and records. None of the ``required_*``
readers has a default: a run whose length, peak learning rate, warmup,
checkpoint cadence or fine-tuning source was not stated does not start, so the
recorded settings are the ones that trained. Each reader raises
``RuntimeError`` naming the variable when it is unset, blank or malformed.
"""

from __future__ import annotations

import math
import os
from typing import Mapping

import torch

MAX_EPOCHS_ENV = "CILIASCOPE_MAX_EPOCHS"
PEAK_LR_ENV = "CILIASCOPE_PEAK_LR"
WARMUP_EPOCHS_ENV = "CILIASCOPE_WARMUP_EPOCHS"
FINETUNE_FROM_ENV = "CILIASCOPE_FINETUNE_FROM"
FINETUNE_HEADS_ENV = "CILIASCOPE_FINETUNE_HEADS"
SAVE_EVERY_ENV = "CILIASCOPE_SAVE_EVERY"
HEAD_POLICIES = ("transfer", "reinitialize")
SEGMENTATION_HEAD_MARKER = ".seg_layers."
POLY_EXPONENT = 0.9


def _required(name: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        raise RuntimeError(f"{name} must be set for a CiliaSCOPE training run")
    return raw.strip()


def _integer(name: str, *, minimum: int) -> int:
    raw = _required(name)
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer of at least {minimum}, got {raw!r}") from exc
    if value < minimum:
        raise RuntimeError(f"{name} must be an integer of at least {minimum}, got {raw!r}")
    return value


def required_epoch_count() -> int:
    """Return ``CILIASCOPE_MAX_EPOCHS``, an integer of at least 1.

    Raises
    ------
    RuntimeError
        If the variable is unset, blank, not an integer or below 1.
    """
    return _integer(MAX_EPOCHS_ENV, minimum=1)


def required_warmup_epochs() -> int:
    """Return ``CILIASCOPE_WARMUP_EPOCHS``, an integer of at least 0.

    Raises
    ------
    RuntimeError
        If the variable is unset, blank, not an integer or negative.
    """
    return _integer(WARMUP_EPOCHS_ENV, minimum=0)


def required_save_every() -> int:
    """Return ``CILIASCOPE_SAVE_EVERY``, the checkpoint interval in epochs (at least 1).

    Raises
    ------
    RuntimeError
        If the variable is unset, blank, not an integer or below 1.
    """
    return _integer(SAVE_EVERY_ENV, minimum=1)


def required_peak_lr() -> float:
    """Return ``CILIASCOPE_PEAK_LR``, a positive learning rate.

    Raises
    ------
    RuntimeError
        If the variable is unset, blank, not a number, not finite, or not
        greater than 0.
    """
    raw = _required(PEAK_LR_ENV)
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{PEAK_LR_ENV} must be a finite positive number, got {raw!r}") from exc
    if not (math.isfinite(value) and value > 0.0):
        raise RuntimeError(f"{PEAK_LR_ENV} must be a finite positive number, got {raw!r}")
    return value


def required_finetune_source() -> str:
    """Return ``CILIASCOPE_FINETUNE_FROM``, the path of the base model's checkpoint.

    Raises
    ------
    RuntimeError
        If the variable is unset or blank, or names no existing file.
    """
    path = _required(FINETUNE_FROM_ENV)
    if not os.path.isfile(path):
        raise RuntimeError(f"{FINETUNE_FROM_ENV} names no file: {path!r}")
    return path


def required_head_policy() -> str:
    """Return ``CILIASCOPE_FINETUNE_HEADS``, one of ``HEAD_POLICIES``.

    Raises
    ------
    RuntimeError
        If the variable is unset or blank, or is not ``transfer`` or
        ``reinitialize``.
    """
    value = _required(FINETUNE_HEADS_ENV)
    if value not in HEAD_POLICIES:
        raise RuntimeError(f"{FINETUNE_HEADS_ENV} must be one of {HEAD_POLICIES}, got {value!r}")
    return value


def warmup_poly_lr(epoch: int, *, peak_lr: float, warmup_epochs: int, total_epochs: int,
                   exponent: float = POLY_EXPONENT) -> float:
    """Learning rate for one epoch: linear warmup to the peak, then nnU-Net's poly decay.

    Parameters
    ----------
    epoch : int
        0-based epoch, in ``0 .. total_epochs - 1``.
    peak_lr : float
        The learning rate reached at the end of warmup.
    warmup_epochs : int
        Warmup length, in ``0 .. total_epochs - 1``.
    total_epochs : int
        Run length in epochs.
    exponent : float, optional
        Poly exponent; ``POLY_EXPONENT`` (0.9) by default.

    Returns
    -------
    float
        The learning rate for ``epoch``.

    Raises
    ------
    ValueError
        If ``epoch`` or ``warmup_epochs`` lies outside its range.

    Notes
    -----
    Warmup epoch e (0-based) trains at peak * (e + 1) / warmup, so the last
    warmup epoch reaches the peak. For the remaining n epochs the rate is
    ``peak_lr * (1 - k / n) ** exponent``, where k counts epochs since
    warmup, starting at zero. With no warmup and the default exponent
    of 0.9 this follows nnU-Net's default polynomial decay.
    """
    if not 0 <= epoch < total_epochs:
        raise ValueError(f"epoch {epoch} is outside 0..{total_epochs - 1}")
    if not 0 <= warmup_epochs < total_epochs:
        raise ValueError("warmup must end before the last epoch")
    if epoch < warmup_epochs:
        return peak_lr * (epoch + 1) / warmup_epochs
    remaining = total_epochs - warmup_epochs
    return peak_lr * (1.0 - (epoch - warmup_epochs) / remaining) ** exponent


class WarmupPolyLR:
    """Sets every parameter group to warmup_poly_lr for the epoch nnU-Net passes to step().

    Stands in for nnU-Net's ``PolyLRScheduler``: it has the same ``step`` and
    ``get_last_lr`` interface.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer whose parameter groups are set.
    peak_lr, warmup_epochs, total_epochs
        As in :func:`warmup_poly_lr`.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, *, peak_lr: float, warmup_epochs: int,
                 total_epochs: int) -> None:
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self._last_lr = [group["lr"] for group in optimizer.param_groups]

    def step(self, current_step: int) -> None:
        """Set every parameter group to the rate for epoch ``current_step``."""
        rate = warmup_poly_lr(current_step, peak_lr=self.peak_lr, warmup_epochs=self.warmup_epochs,
                              total_epochs=self.total_epochs)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self._last_lr = [rate for _ in self.optimizer.param_groups]

    def get_last_lr(self) -> list[float]:
        """Return the rate last set, one entry per parameter group."""
        return list(self._last_lr)


def transfer_pretrained_weights(target: Mapping[str, torch.Tensor], source: Mapping[str, torch.Tensor], *,
                                heads: str) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Return the state to load into the new network and the keys taken from the base model.

    Parameters
    ----------
    target : Mapping[str, torch.Tensor]
        The new network's ``state_dict``.
    source : Mapping[str, torch.Tensor]
        The base checkpoint's ``network_weights``; a leading ``module.`` (from
        a DDP-wrapped network) is stripped from its keys.
    heads : str
        ``"transfer"`` takes every weight, segmentation heads included;
        ``"reinitialize"`` leaves every key containing ``.seg_layers.`` as
        initialised in ``target``.

    Returns
    -------
    tuple of (dict[str, torch.Tensor], list[str])
        The merged state, and the keys whose values came from ``source``.

    Raises
    ------
    ValueError
        If ``heads`` is not a known policy, or a transferred key is missing
        from the base checkpoint or has a different shape there.

    Notes
    -----
    Every weight of the new network must exist in the base checkpoint with the
    same shape, except the segmentation heads when they are reinitialised.
    Upstream nnU-Net always reinitialises the heads; a fine-tune on the same
    labels can keep them, which the job states as heads="transfer".
    """
    if heads not in HEAD_POLICIES:
        raise ValueError(f"heads must be one of {HEAD_POLICIES}, got {heads!r}")
    base = {key.removeprefix("module."): value for key, value in source.items()}
    merged = dict(target)
    taken = []
    for key, value in target.items():
        if SEGMENTATION_HEAD_MARKER in key and heads == "reinitialize":
            continue
        if key not in base:
            raise ValueError(f"the base checkpoint lacks {key}; its network layout differs from this run's plans")
        if tuple(base[key].shape) != tuple(value.shape):
            raise ValueError(
                f"{key} has shape {tuple(base[key].shape)} in the base checkpoint and "
                f"{tuple(value.shape)} in this run's network"
            )
        merged[key] = base[key]
        taken.append(key)
    return merged, taken
