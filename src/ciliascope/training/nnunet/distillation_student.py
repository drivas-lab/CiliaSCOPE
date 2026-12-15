"""Student-side plumbing for offline-logit distillation.

The distillation student is a two-channel multi-head network trained to match a
three-channel teacher's precomputed logits. The teacher's segmentation logits,
base-heatmap logits, and in-field validity mask are dense maps at the case's
preprocessed geometry, so they must ride the student's spatial augmentation and
patch crop pixel-for-pixel with the input. This module carries them through the
dataloader as extra channels stacked onto the input image: the loader appends
``[teacher_seg..., teacher_base, teacher_valid_mask]`` before the shared dihedral
transform and crop, and the trainer splits them back off before the two-channel
network forward.
"""

from __future__ import annotations

import numpy as np
import torch

#: The teacher contributes ``num_seg_classes`` segmentation-logit planes, one
#: base-heatmap-logit plane, and one in-field validity mask plane, stacked in that
#: order after the student's input planes.
BASE_LOGIT_PLANES: int = 1
VALID_MASK_PLANES: int = 1


def stack_teacher_planes(
    data: np.ndarray,
    teacher_seg_logits: np.ndarray,
    teacher_base_logits: np.ndarray,
    teacher_valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Append teacher seg, base, and in-field valid-mask planes to ``data`` along channel axis.

    Parameters
    ----------
    data : np.ndarray
        ``(C, *spatial)`` input at the case's preprocessed geometry; every
        spatial axis before the last two must be singleton.
    teacher_seg_logits : np.ndarray
        ``(num_classes, H, W)`` teacher segmentation logits at that geometry.
    teacher_base_logits : np.ndarray
        ``(1, H, W)`` teacher base-heatmap logits at that geometry.
    teacher_valid_mask : np.ndarray | None
        ``(1, H, W)`` or ``(H, W)`` in-field mask (``1.0`` inside the original
        field, ``0.0`` in zero-padded borders). When ``None`` (for example when
        stacking onto a whole uncropped case before ``crop_and_pad_nd(..., 0)``)
        an all-ones ``(1, H, W)`` plane is used.

    Returns
    -------
    np.ndarray
        ``data`` followed by the teacher seg planes, the base plane and the
        valid-mask plane, each reshaped to ``data``'s spatial shape; the
        teacher planes are float32.

    Raises
    ------
    ValueError
        If ``data`` carries a non-singleton depth, if the seg logits are not
        3-D or their plane differs from ``data``'s ``(H, W)``, or if the base
        logits or valid mask are not one plane at that ``(H, W)``.
    """
    data = np.asarray(data)
    seg = np.asarray(teacher_seg_logits, dtype=np.float32)
    base = np.asarray(teacher_base_logits, dtype=np.float32)
    spatial = data.shape[1:]
    plane_hw = tuple(int(v) for v in spatial[-2:])
    if int(np.prod(spatial[:-2])) != 1:
        raise ValueError(
            f"input geometry {spatial} carries a non-singleton depth; the two-channel "
            "distillation student is defined for the 2D configuration"
        )
    if seg.ndim != 3 or seg.shape[1:] != plane_hw:
        raise ValueError(
            f"teacher seg logits spatial shape {seg.shape[1:]} does not match the "
            f"input plane {plane_hw}; the teacher logits were computed on a "
            "different grid than the student input"
        )
    if base.shape[0] != BASE_LOGIT_PLANES or base.shape[1:] != plane_hw:
        raise ValueError(
            f"teacher base logits shape {base.shape} does not match one plane at the "
            f"input plane {plane_hw}"
        )
    if teacher_valid_mask is None:
        valid = np.ones((VALID_MASK_PLANES, *plane_hw), dtype=np.float32)
    else:
        valid = np.asarray(teacher_valid_mask, dtype=np.float32)
        if valid.ndim == 2:
            valid = valid[None]
        if valid.shape[0] != VALID_MASK_PLANES or valid.shape[1:] != plane_hw:
            raise ValueError(
                f"teacher valid mask shape {valid.shape} does not match one plane at the "
                f"input plane {plane_hw}"
            )
    seg = seg.reshape((seg.shape[0], *spatial))
    base = base.reshape((BASE_LOGIT_PLANES, *spatial))
    valid = valid.reshape((VALID_MASK_PLANES, *spatial))
    return np.concatenate([data, seg, base, valid], axis=0)


def split_student_batch(
    data: torch.Tensor,
    num_input_channels: int,
    num_seg_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a stacked batch into ``(student_input, teacher_seg, teacher_base, valid_mask)``.

    Inverse of :func:`stack_teacher_planes` at the batch level.

    Parameters
    ----------
    data : torch.Tensor
        ``(B, C, ...)`` stacked batch, channel axis 1.
    num_input_channels : int
        Number of leading student-input planes.
    num_seg_classes : int
        Number of teacher segmentation-logit planes that follow them.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Contiguous slices along axis 1: the first ``num_input_channels``
        planes (student input), the next ``num_seg_classes`` (teacher
        segmentation logits), the next plane (teacher base-heatmap logit) and
        the last plane (in-field validity mask, ``1.0`` inside the field,
        ``0.0`` in zero-padded borders).

    Raises
    ------
    ValueError
        If axis 1 does not hold exactly
        ``num_input_channels + num_seg_classes + 2`` planes.
    """
    expected = num_input_channels + num_seg_classes + BASE_LOGIT_PLANES + VALID_MASK_PLANES
    if data.shape[1] != expected:
        raise ValueError(
            f"stacked student batch has {data.shape[1]} channels; expected "
            f"{expected} = {num_input_channels} input + {num_seg_classes} teacher seg "
            f"+ {BASE_LOGIT_PLANES} teacher base + {VALID_MASK_PLANES} valid mask"
        )
    seg_end = num_input_channels + num_seg_classes
    base_end = seg_end + BASE_LOGIT_PLANES
    student_input = data[:, :num_input_channels]
    teacher_seg = data[:, num_input_channels:seg_end]
    teacher_base = data[:, seg_end:base_end]
    valid_mask = data[:, base_end:]
    return (
        student_input.contiguous(),
        teacher_seg.contiguous(),
        teacher_base.contiguous(),
        valid_mask.contiguous(),
    )


def combine_student_loss(
    supervised_loss: torch.Tensor,
    distillation_total: torch.Tensor,
    distillation_weight: float,
) -> torch.Tensor:
    """``supervised + weight * distillation``; the weight balances the two terms.

    Parameters
    ----------
    supervised_loss : torch.Tensor
        The student's loss against the annotations.
    distillation_total : torch.Tensor
        The loss against the teacher's logits.
    distillation_weight : float
        Non-negative weight on ``distillation_total``.

    Returns
    -------
    torch.Tensor
        ``supervised_loss + distillation_weight * distillation_total``; at
        weight 0 the ``supervised_loss`` tensor itself.

    Raises
    ------
    ValueError
        If ``distillation_weight`` is negative.
    """
    weight = float(distillation_weight)
    if weight < 0.0:
        raise ValueError(f"distillation weight must be non-negative, got {weight}")
    if weight == 0.0:
        return supervised_loss
    return supervised_loss + weight * distillation_total
