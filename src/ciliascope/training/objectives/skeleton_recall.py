"""The skeleton-recall objective: its loss terms and the transforms that build its target.

The published Skeleton Recall Loss method adds to nnU-Net's Dice+CE a soft
recall of the prediction over a tubed skeleton of the ground truth (the 2-D
skeleton dilated twice by the 3x3 cross, a radius-2 diamond, and masked by
the ground truth), which rewards keeping thin structures connected. On cilia
two to three pixels wide that tube covers nearly the whole mask, so CiliaSCOPE
also trains with a centreline variant whose target is the bare 1-px skeleton.
:class:`SkeletonTransform` builds either target from each augmented
segmentation; :class:`DownsampleSkelForDSTransform` gives it a
deep-supervision pyramid; :class:`SoftSkeletonRecallLoss` is the recall term
and :class:`DC_SkelREC_and_CE_loss` combines it with Dice and cross-entropy.
"""

from typing import Callable, List, Tuple, Union

import numpy as np
import torch
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from skimage.morphology import dilation, skeletonize
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
from nnunetv2.utilities.ddp_allgather import AllGatherGrad
from nnunetv2.utilities.helpers import softmax_helper_dim1


class SoftSkeletonRecallLoss(nn.Module):
    """Negative soft recall of the foreground classes over the skeleton target.

    Parameters
    ----------
    apply_nonlin : Callable
        Applied to the network output before scoring (softmax over the class
        axis in :class:`DC_SkelREC_and_CE_loss`); ``None`` scores the output
        as given.
    batch_dice : bool
        Sum the recall's numerator and denominator over the batch before
        dividing, instead of per sample.
    do_bg : bool
        Must be false: the background class is never scored.
    smooth : float
        Additive smoothing in numerator and denominator.
    ddp : bool
        With ``batch_dice``, also all-gather the sums across distributed
        processes.

    Raises
    ------
    RuntimeError
        If ``do_bg`` is true. The default is true, so every caller must pass
        ``do_bg=False``.

    Notes
    -----
    ``forward(x, y, loss_mask=None)`` takes logits ``x`` of shape
    ``(B, C, *spatial)`` and the skeleton target ``y``, a label map
    ``(B, 1, *spatial)`` (or ``(B, *spatial)``) or, when its shape equals that
    of ``x``, a one-hot encoding. With ``p_c`` the probability of foreground
    class ``c >= 1``, ``S_c`` the one-hot skeleton of class ``c`` and ``m`` the
    optional loss mask, sums run over the spatial axes::

        rec_{b,c} = (sum(p_c * S_c * m) + smooth) / max(sum(S_c * m) + smooth, 1e-8)
        loss = -mean_{b,c} rec_{b,c}

    With ``batch_dice`` the sums also run over the batch and the mean is over
    classes only. The target and its sums carry no gradient.
    """

    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True):
        super(SoftSkeletonRecallLoss, self).__init__()

        if do_bg:
            raise RuntimeError("skeleton recall does not work with background")
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp

    def forward(self, x, y, loss_mask=None):
        shp_x, shp_y = x.shape, y.shape

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        x = x[:, 1:]

        # make everything shape (b, c)
        axes = list(range(2, len(shp_x)))

        with torch.no_grad():
            if len(shp_x) != len(shp_y):
                y = y.view((shp_y[0], 1, *shp_y[1:]))

            if all([i == j for i, j in zip(shp_x, shp_y)]):
                # if this is the case then gt is probably already a one hot encoding
                y_onehot = y[:, 1:]
            else:
                gt = y.long()
                y_onehot = torch.zeros(shp_x, device=x.device, dtype=y.dtype)
                y_onehot.scatter_(1, gt, 1)
                y_onehot = y_onehot[:, 1:]

            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

        inter_rec = (x * y_onehot).sum(axes) if loss_mask is None else (x * y_onehot * loss_mask).sum(axes)

        if self.ddp and self.batch_dice:
            inter_rec = AllGatherGrad.apply(inter_rec).sum(0)
            sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

        if self.batch_dice:
            inter_rec = inter_rec.sum(0)
            sum_gt = sum_gt.sum(0)

        rec = (inter_rec + self.smooth) / (torch.clip(sum_gt+self.smooth, 1e-8))

        rec = rec.mean()
        return -rec


class DC_SkelREC_and_CE_loss(nn.Module):
    """nnU-Net's Dice+CE with the soft skeleton-recall term added.

    The weights need not sum to one.

    Parameters
    ----------
    soft_dice_kwargs : dict
        Keyword arguments of ``dice_class``, which is built with
        ``apply_nonlin=softmax_helper_dim1``.
    soft_skelrec_kwargs : dict
        Keyword arguments of :class:`SoftSkeletonRecallLoss`, built with the
        same softmax; must include ``do_bg=False``.
    ce_kwargs : dict
        Keyword arguments of nnU-Net's ``RobustCrossEntropyLoss``;
        ``ignore_index`` is set to ``ignore_label`` when that is given.
    weight_ce, weight_dice, weight_srec
        Weights of the three terms; a term whose weight is ``0`` is not
        evaluated. ``weight_srec`` is an attribute the trainers overwrite each
        epoch to apply the warmup of
        :mod:`ciliascope.training.objectives.loss_warmup`.
    ignore_label
        Label excluded from all three terms, or ``None``.
    dice_class
        Soft Dice implementation; nnU-Net's ``MemoryEfficientSoftDiceLoss``
        by default.

    Notes
    -----
    ``forward(net_output, target, skel)`` takes logits ``(B, C, *spatial)``,
    the segmentation label map ``target`` ``(B, 1, *spatial)`` and the
    skeleton label map ``skel`` of the same shape, and returns::

        weight_ce * CE + weight_dice * Dice + weight_srec * SkelRec

    where ``Dice`` and ``SkelRec`` are the negative soft Dice and negative
    soft recall (both decrease as the prediction improves). With an
    ``ignore_label``, pixels carrying it are masked out of Dice and recall
    (their target set to 0), excluded from CE through ``ignore_index``, and
    CE is skipped when no pixel is left.
    """

    def __init__(self, soft_dice_kwargs, soft_skelrec_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_srec=1,
                 ignore_label=None, dice_class=MemoryEfficientSoftDiceLoss):
        super(DC_SkelREC_and_CE_loss, self).__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.weight_srec = weight_srec
        self.ignore_label = ignore_label

        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = dice_class(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)
        self.srec = SoftSkeletonRecallLoss(apply_nonlin=softmax_helper_dim1, **soft_skelrec_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor, skel: torch.Tensor):
        """Return the weighted Dice + CE + skeleton-recall loss.

        Parameters
        ----------
        net_output : torch.Tensor
            Logits, ``(B, C, *spatial)``.
        target : torch.Tensor
            Segmentation label map, ``(B, 1, *spatial)``; the channel axis
            must be 1.
        skel : torch.Tensor
            Skeleton label map of the same shape, from
            :class:`SkeletonTransform`.

        Returns
        -------
        torch.Tensor
            Scalar loss, as in the class Notes.
        """

        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = target != self.ignore_label
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            target_dice = torch.where(mask, target, 0)
            target_skel = torch.where(mask, skel, 0)
            num_fg = mask.sum()
        else:
            target_dice = target
            target_skel = skel
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        srec_loss = self.srec(net_output, target_skel, loss_mask=mask) \
            if self.weight_srec != 0 else 0
        ce_loss = self.ce(net_output, target[:, 0]) \
            if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else 0

        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_srec * srec_loss
        return result


class SkeletonTransform(BasicTransform):
    """Compute the skeleton target of the segmentation under the key ``"skel"``.

    Parameters
    ----------
    do_tube : bool
        True for the published tubed target, false for the bare 1-px
        centreline.

    Notes
    -----
    The input is ``data_dict["segmentation"]``, ``(C, *spatial)``; only
    channel 0 is read and written. Its foreground (label ``> 0``, all classes
    together) is skeletonized with :func:`skimage.morphology.skeletonize`.
    For the tubed target the skeleton is dilated twice with skimage's default
    footprint, the 3x3 cross, which gives a radius-2 diamond. Either skeleton
    is then multiplied by the segmentation labels, so it is restricted to the
    ground truth and each pixel carries its class label. The result is an
    ``int16`` tensor of the segmentation's shape, all zero where there is no
    foreground.

    On a 2-D plane the skeleton is computed inside the foreground's tight
    bounding box padded by one background pixel (and the dilation inside that
    box grown by two pixels, clipped to the image), so sparse patches avoid
    thinning empty background while producing the same skeleton.
    """

    def __init__(self, *, do_tube: bool):
        super().__init__()
        self.do_tube = do_tube

    def apply(self, data_dict, **params):
        seg_all = data_dict['segmentation'].numpy()
        bin_seg = (seg_all > 0)
        seg_all_skel = np.zeros_like(bin_seg, dtype=np.int16)

        # Skeletonize inside the tight foreground bounding box on 2D slices so sparse
        # patches avoid thinning empty background while producing the exact same skeleton.
        fg_plane = bin_seg[0]
        if fg_plane.ndim == 2:
            ys, xs = np.nonzero(fg_plane)
            if ys.size > 0:
                h, w = fg_plane.shape
                r0, r1 = int(ys.min()), int(ys.max()) + 1
                c0, c1 = int(xs.min()), int(xs.max()) + 1
                sub = np.pad(fg_plane[r0:r1, c0:c1], 1, mode='constant', constant_values=False)
                skel_sub = (skeletonize(sub)[1:-1, 1:-1] > 0).astype(np.int16)
                if self.do_tube:
                    dr0, dr1 = max(0, r0 - 2), min(h, r1 + 2)
                    dc0, dc1 = max(0, c0 - 2), min(w, c1 + 2)
                    tube_buf = np.zeros((dr1 - dr0, dc1 - dc0), dtype=np.int16)
                    tube_buf[r0 - dr0:r1 - dr0, c0 - dc0:c1 - dc0] = skel_sub
                    tube_buf = dilation(dilation(tube_buf))
                    tube_buf *= seg_all[0, dr0:dr1, dc0:dc1].astype(np.int16)
                    seg_all_skel[0, dr0:dr1, dc0:dc1] = tube_buf
                else:
                    skel_sub *= seg_all[0, r0:r1, c0:c1].astype(np.int16)
                    seg_all_skel[0, r0:r1, c0:c1] = skel_sub
        elif not np.sum(fg_plane) == 0:
            skel = skeletonize(fg_plane)
            skel = (skel > 0).astype(np.int16)
            if self.do_tube:
                skel = dilation(dilation(skel))
            skel *= seg_all[0].astype(np.int16)
            seg_all_skel[0] = skel

        data_dict["skel"] = torch.from_numpy(seg_all_skel)
        return data_dict


class DownsampleSkelForDSTransform(BasicTransform):
    """Deep-supervision pyramid for the ``"skel"`` key.

    Replaces ``data_dict["skel"]`` with a list of one target per scale, so the
    loss wrapper zips skeleton against segmentation scale for scale.

    Parameters
    ----------
    ds_scales : Union[List, Tuple]
        One scale factor per deep-supervision output, a number or one factor
        per spatial axis; a scale of all ones keeps the input tensor itself.
    pooling : str
        ``"nearest"`` or ``"max"``.

    Raises
    ------
    ValueError
        If ``pooling`` is neither.

    Notes
    -----
    ``pooling="nearest"`` samples each scale by ``nearest-exact``
    interpolation to ``round(size * scale)``, as the segmentation itself is
    downsampled; the tubed target is wide enough to survive it.
    ``pooling="max"`` max-pools to ``max(1, round(size * scale))``, so a 1-px
    centreline stays present at coarse scales instead of vanishing under
    subsampling. In 2-D each scale is max-pooled from the previous one with
    an integer kernel when the sizes divide exactly, and by adaptive max
    pooling from full resolution otherwise; 3-D uses adaptive max pooling,
    and any other dimensionality falls back to ``nearest-exact``. Every
    output keeps the input's dtype.
    """

    def __init__(self, ds_scales: Union[List, Tuple], *, pooling: str):
        super().__init__()
        if pooling not in ("nearest", "max"):
            raise ValueError(f"pooling must be 'nearest' or 'max', got {pooling!r}")
        self.ds_scales = ds_scales
        self.pooling = pooling

    def apply(self, data_dict, **params):
        if self.pooling == "nearest":
            return self._apply_nearest(data_dict)
        skel = data_dict['skel']
        results = []
        spatial_dims = skel.ndim - 1
        dtype = skel.dtype
        skel_f = None
        prev_f = None
        prev_shape = tuple(int(v) for v in skel.shape[1:])
        full_shape = prev_shape
        for s in self.ds_scales:
            if not isinstance(s, (tuple, list)):
                s = [s] * spatial_dims
            else:
                assert len(s) == spatial_dims

            if all([i == 1 for i in s]):
                results.append(skel)
                if skel_f is None and spatial_dims == 2:
                    skel_f = skel[None].float()
                    prev_f = skel_f
                    prev_shape = full_shape
            else:
                new_shape = tuple(max(1, round(i * j)) for i, j in zip(full_shape, s))
                if skel_f is None:
                    skel_f = skel[None].float()
                    prev_f = skel_f
                    prev_shape = full_shape
                if (
                    spatial_dims == 2
                    and prev_f is not None
                    and new_shape[0] <= prev_shape[0]
                    and new_shape[1] <= prev_shape[1]
                    and prev_shape[0] % new_shape[0] == 0
                    and prev_shape[1] % new_shape[1] == 0
                ):
                    kh = prev_shape[0] // new_shape[0]
                    kw = prev_shape[1] // new_shape[1]
                    pooled = (
                        prev_f
                        if kh == 1 and kw == 1
                        else F.max_pool2d(prev_f, kernel_size=(kh, kw), stride=(kh, kw))
                    )
                    prev_f = pooled
                    prev_shape = new_shape
                elif spatial_dims == 2:
                    pooled = F.adaptive_max_pool2d(skel_f, new_shape)
                    if full_shape[0] % new_shape[0] == 0 and full_shape[1] % new_shape[1] == 0:
                        prev_f = pooled
                        prev_shape = new_shape
                elif spatial_dims == 3:
                    pooled = F.adaptive_max_pool3d(skel_f, new_shape)
                else:
                    pooled = F.interpolate(skel_f, new_shape, mode='nearest-exact')
                results.append(pooled[0].to(dtype))
        data_dict['skel'] = results
        return data_dict

    def _apply_nearest(self, data_dict):
        skel = data_dict['skel']
        results = []
        for s in self.ds_scales:
            if not isinstance(s, (tuple, list)):
                s = [s] * (skel.ndim - 1)
            else:
                assert len(s) == skel.ndim - 1
            if all([i == 1 for i in s]):
                results.append(skel)
            else:
                new_shape = [round(i * j) for i, j in zip(skel.shape[1:], s)]
                # interpolate is not defined for integer tensors
                results.append(
                    F.interpolate(skel[None].float(), new_shape, mode='nearest-exact')[0].to(skel.dtype)
                )
        data_dict['skel'] = results
        return data_dict
