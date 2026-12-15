"""Masked per-head losses and their fixed-weight combination.

The multi-head cilium network trains a segmentation loss alongside its
auxiliary-head losses. This module provides the masked smooth-L1 loss the
nucleus-distance head uses and the fixed-weight sum of the scalar task
losses. The base head's endpoint-side loss is in
:mod:`ciliascope.training.objectives.aux_heads_loss`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

def _masked_mean(per_element: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of a non-negative per-element loss over valid pixels and channels.

    ``per_element`` is ``(B, C, H, W)``; ``valid`` is ``(B, H, W)`` boolean
    and broadcasts over the channel axis. The result is
    ``sum(per_element * valid) / (C * count(valid))``, one mean over every
    valid element of the batch. With no valid pixels the masked sum, exactly
    ``0`` with a zero gradient, is returned without the division, so an empty
    mask contributes nothing rather than a ``NaN``.
    """
    mask = valid.unsqueeze(1)  # (B, 1, H, W) broadcast over channels
    masked = per_element * mask
    denom = mask.expand_as(per_element).sum()
    total = masked.sum()
    if denom == 0:
        return total  # exactly 0.0, gradient-safe
    return total / denom


def masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """Smooth-L1 (Huber) regression loss averaged over valid pixels and channels.

    Parameters
    ----------
    pred : torch.Tensor
        Prediction, ``(B, C, H, W)``.
    target : torch.Tensor
        Target of the same shape, in the units of ``pred`` (pixels for the
        nucleus signed distance).
    valid : torch.Tensor
        Boolean ``(B, H, W)`` mask, broadcast over channels.
    beta : float
        Residual at which the loss turns from quadratic to linear.

    Returns
    -------
    torch.Tensor
        Scalar: the mean of the per-element loss over the ``C * count(valid)``
        valid elements, or exactly ``0`` (zero gradient, not ``NaN``) when
        ``valid`` is empty.

    Notes
    -----
    Per element, with residual ``r = pred - target``
    (:func:`torch.nn.functional.smooth_l1_loss`, ``reduction="none"``)::

        l(r) = 0.5 * r**2 / beta    if |r| < beta
               |r| - 0.5 * beta     otherwise

    The linear tail keeps the signed-distance regression robust to the large
    residuals of a far-off prediction while staying smooth near zero.
    """
    per_element = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    return _masked_mean(per_element, valid)


class FixedWeightedMultiTaskLoss(nn.Module):
    """Combine per-task scalar losses with explicit fixed weights.

    ``forward`` returns ``sum_t w_t * L_t`` over ``task_names`` in their
    order, where ``L_t`` is the scalar loss passed under key ``t`` and
    ``w_t`` its weight. The weights are part of the training recipe's
    provenance (:meth:`to_config`); the module has no learned task-weight
    parameters.

    Parameters
    ----------
    seg_loss : nn.Module
        The segmentation criterion. It is held as a submodule and not called
        by ``forward``: the trainer evaluates it and passes its value in
        under ``"seg"``.
    task_weights : Mapping[str, float]
        One weight per task name; converted to ``float``.
    task_names : Sequence[str]
        Tasks to combine, in summation order. Defaults to
        :attr:`DEFAULT_TASK_NAMES`.

    Attributes
    ----------
    seg_loss : nn.Module
        As passed.
    task_names : tuple[str, ...]
        As passed, as a tuple.
    task_weights : dict[str, float]
        The validated weights, keyed by task name.

    Raises
    ------
    ValueError
        If the keys of ``task_weights`` differ from ``task_names``, or a
        weight is non-finite or negative.
    """

    #: The multi-head network's full head-loss set, the default so a caller
    #: who omits ``task_names`` weights every head rather than silently
    #: dropping the auxiliary heads.
    DEFAULT_TASK_NAMES = ("seg", "base", "nucleus_distance")

    def __init__(
        self,
        *,
        seg_loss: nn.Module,
        task_weights: Mapping[str, float],
        task_names: Sequence[str] = DEFAULT_TASK_NAMES,
    ) -> None:
        super().__init__()
        self.seg_loss = seg_loss
        self.task_names = tuple(task_names)
        provided = set(task_weights)
        expected = set(self.task_names)
        if provided != expected:
            missing = sorted(expected - provided)
            extra = sorted(provided - expected)
            raise ValueError(
                "FixedWeightedMultiTaskLoss received weights that do not match "
                f"its task set; missing={missing}, extra={extra}."
            )
        weights = {name: float(task_weights[name]) for name in self.task_names}
        non_finite = {
            name: value
            for name, value in weights.items()
            if not math.isfinite(value)
        }
        if non_finite:
            raise ValueError(f"task weights must be finite, got {non_finite}")
        negative = {name: value for name, value in weights.items() if value < 0.0}
        if negative:
            raise ValueError(f"task weights must be non-negative, got {negative}")
        self.task_weights = weights

    def forward(self, losses: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return the weighted sum of the scalar task losses.

        Parameters
        ----------
        losses : Mapping[str, torch.Tensor]
            One scalar loss per task name, exactly the keys of
            ``task_names``.

        Returns
        -------
        torch.Tensor
            Scalar ``sum_t w_t * L_t``, accumulated in ``task_names`` order
            from a zero of the first loss's dtype and device.

        Raises
        ------
        ValueError
            If the keys of ``losses`` differ from ``task_names``.
        """
        provided = set(losses)
        expected = set(self.task_names)
        if provided != expected:
            missing = sorted(expected - provided)
            extra = sorted(provided - expected)
            raise ValueError(
                "FixedWeightedMultiTaskLoss received losses that do not match "
                f"its task set; missing={missing}, unweighted_extra={extra}."
            )
        reference = next(iter(losses.values()))
        total = reference.new_zeros(())
        for name in self.task_names:
            total = total + losses[name] * self.task_weights[name]
        return total

    def to_config(self) -> dict[str, object]:
        """Return the serializable loss-combination recipe."""
        return {
            "kind": "fixed_weighted_sum",
            "task_weights": {
                name: self.task_weights[name]
                for name in self.task_names
            },
        }
