"""Frozen-parent neural architecture with a zero-gated acetylated-tubulin branch.

The network reads three channel slots ``[DAPI, ARL13B, AcTub]``. A slot counts as
absent when every value in it has magnitude at most 1e-6. When no sample in a
batch supplies acetylated tubulin, ``AcTubBranchNet`` routes ``[DAPI, ARL13B]``
directly through the frozen parent ResEnc backbone and auxiliary heads, so ARL13B
segmentation, mask geometry and base-side orientation are bit-identical to the
parent's.

When acetylated tubulin is present, a dedicated pretrained early encoder
(``stem + stages[0..2]``) and lightweight zero-initialized spatial residual
adapters (on deep encoder stages, decoder stages, and the finest segmentation
logit head) adapt the representation to suppress cytoplasmic microtubules and
recover dim axonemes without modifying any frozen parent parameter. For
dual-stain inputs (both ARL13B and AcTub present), zero-initialized residual
gates fuse AcTub features into the frozen ARL13B stream so dual-stain starts at
exact parent parity.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from ciliascope.training.nnunet.aux_heads_network import ResEncAuxHeadsNet


ENC_ADAPTER_STAGES: tuple[int, ...] = (3, 4, 5)
DEC_ADAPTER_STAGES: tuple[int, ...] = (2, 3, 4, 5, 6)
#: Checkpoint-compatibility constants for ``nnUNetTrainerAcTubBranchLC``.
#: Neither value is serialized inside nnU-Net ``.pth`` checkpoints, so changing
#: them alters predictions of existing LC checkpoints; treat them as frozen once
#: checkpoints are packaged (create a new trainer class if changing them).
LOCAL_CONTRAST_KERNEL: int = 35
#: Variance floor in z-score^2 units for local-contrast normalization. A floor of
#: 1.0 (sigma_floor = 1.0 z-score unit) preserves full local contrast on bright
#: and medium axonemes while preventing amplification of dim background
#: microtubules in sparse fields.
LOCAL_CONTRAST_VAR_FLOOR: float = 1.0


class LocalContrastFrontEnd(nn.Module):
    """Differentiable local-contrast and range-compressed views of the AcTub plane.

    Parameters
    ----------
    kernel_size : int, optional
        Side of the square box window for the local mean and variance, in
        pixels; odd and at least 3 (35 by default).
    var_floor : float, optional
        Variance floor in z-score^2 units; positive (1.0 by default).

    Raises
    ------
    ValueError
        If ``kernel_size`` is even or below 3, or ``var_floor`` is not positive.

    Notes
    -----
    For the AcTub plane ``a``, with ``mu`` and ``mu2`` the box means of ``a``
    and ``a**2`` over the reflect-padded window and
    ``var = max(mu2 - mu**2, 0)``, the front end returns the four channels
    ``(dapi, a, clamp((a - mu) / sqrt(var + var_floor), -10, 10), asinh(a))``,
    computed in float32 and cast back to the AcTub dtype.
    """

    def __init__(
        self,
        kernel_size: int = LOCAL_CONTRAST_KERNEL,
        var_floor: float = LOCAL_CONTRAST_VAR_FLOOR,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1 or kernel_size < 3:
            raise ValueError(f"kernel_size must be odd >= 3, got {kernel_size}")
        if var_floor <= 0.0:
            raise ValueError(f"var_floor must be positive, got {var_floor}")
        self.kernel_size = int(kernel_size)
        self.pad = self.kernel_size // 2
        self.var_floor = float(var_floor)

    def forward(self, dapi: torch.Tensor, actub: torch.Tensor) -> torch.Tensor:
        """Return the four-channel ``(B, 4, H, W)`` stack described in the class Notes.

        Raises
        ------
        ValueError
            If either spatial dimension is not larger than ``kernel_size // 2``
            (reflect padding needs it).
        """
        if actub.shape[-2] <= self.pad or actub.shape[-1] <= self.pad:
            raise ValueError(
                f"LocalContrastFrontEnd(kernel_size={self.kernel_size}) requires spatial "
                f"dimensions > {self.pad} for reflect padding, got {tuple(actub.shape[-2:])}"
            )
        a = actub.float()
        a_pad = F.pad(a, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        mu = F.avg_pool2d(a_pad, kernel_size=self.kernel_size, stride=1)
        mu2 = F.avg_pool2d(a_pad * a_pad, kernel_size=self.kernel_size, stride=1)
        var = (mu2 - mu * mu).clamp_min(0.0)
        local_z = ((a - mu) / torch.sqrt(var + self.var_floor)).clamp(-10.0, 10.0)
        asinh_a = torch.asinh(a)
        return torch.cat((dapi, actub, local_z.to(actub.dtype), asinh_a.to(actub.dtype)), dim=1)


class SpatialResidualAdapter(nn.Module):
    """Bottleneck 1x1 -> 3x3 -> zero-init 1x1 residual adapter with dual-stain scaling.

    ``forward(feature, ac_only_f, both_f)`` returns
    ``feature + (ac_only_f + tanh(both_scale) * both_f) * delta(feature)``, where
    ``delta`` is 1x1 conv, instance norm, leaky ReLU, 3x3 conv, instance norm,
    leaky ReLU, zero-initialised 1x1 conv, and ``both_scale`` starts at zero. At
    initialisation the adapter is the identity; a sample with neither flag set
    passes through unchanged.

    Parameters
    ----------
    channels : int
        Feature channels in and out.
    bottleneck : int
        Bottleneck width.
    """

    def __init__(self, channels: int, bottleneck: int) -> None:
        super().__init__()
        self.down = nn.Conv2d(channels, bottleneck, kernel_size=1, bias=False)
        self.norm = nn.InstanceNorm2d(bottleneck, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.spatial = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(bottleneck, eps=1e-5, affine=True)
        self.up = nn.Conv2d(bottleneck, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.both_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        feature: torch.Tensor,
        ac_only_f: torch.Tensor,
        both_f: torch.Tensor,
    ) -> torch.Tensor:
        gate = ac_only_f + torch.tanh(self.both_scale) * both_f
        h = self.act(self.norm(self.down(feature)))
        h = self.act(self.norm2(self.spatial(h)))
        delta = self.up(h)
        return feature + gate.to(delta.dtype) * delta


class DualStainGate(nn.Module):
    """Zero-initialized spatial residual fusion from AcTub features into ARL13B features.

    ``forward(arl_feat, ac_feat)`` returns the residual only: 1x1 conv over the
    concatenated features, instance norm, leaky ReLU, zero-initialised 1x1
    conv; it is zero at initialisation. The caller adds it to the ARL13B
    feature.

    Parameters
    ----------
    channels : int
        Channels of each input feature and of the output.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.norm = nn.InstanceNorm2d(channels, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, arl_feat: torch.Tensor, ac_feat: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(self.fuse(torch.cat((arl_feat, ac_feat), dim=1))))
        return self.out(h)


def _replace_stem_in_channels(stem: nn.Module, new_in_channels: int) -> nn.Module:
    """Clone a ResEnc stem and widen its first conv from 2 to ``new_in_channels``."""
    cloned = deepcopy(stem)
    first_conv = cloned.convs[0].conv
    if first_conv.in_channels == new_in_channels:
        return cloned
    new_conv = nn.Conv2d(
        new_in_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        dilation=first_conv.dilation,
        groups=first_conv.groups,
        bias=first_conv.bias is not None,
    )
    with torch.no_grad():
        nn.init.zeros_(new_conv.weight)
        new_conv.weight[:, : first_conv.in_channels].copy_(first_conv.weight)
        if first_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(first_conv.bias)
    cloned.convs[0].conv = new_conv
    if hasattr(cloned.convs[0], "all_modules"):
        cloned.convs[0].all_modules[0] = new_conv
    return cloned


class AcTubBranchNet(ResEncAuxHeadsNet):
    """Single-checkpoint 3-slot cilium network preserving exact parent ARL13B parity.

    Extends :class:`~ciliascope.training.nnunet.aux_heads_network.ResEncAuxHeadsNet`
    over the 2-channel parent. Added modules: an AcTub early encoder (a copy of
    the parent's stem, widened to 4 inputs under the local-contrast front end,
    and of its first ``min(3, n_stages)`` stages) reading ``[DAPI, AcTub]``;
    zero-initialised dual-stain fusion gates at those stages; residual
    adapters on encoder stages ``ENC_ADAPTER_STAGES`` (bottleneck 32) and
    decoder stages ``DEC_ADAPTER_STAGES`` (bottleneck 32 at 256 channels or
    more, else 16) that exist in the parent; and a zero-initialised 1x1
    finest-resolution segmentation logit delta. Every parent parameter is
    frozen at construction.

    Parameters
    ----------
    base_net_2ch : nn.Module
        The constructed 2-channel parent network.
    seg_only_forward : bool, optional
        As in ``ResEncAuxHeadsNet``.
    use_local_contrast : bool, optional
        Feed the AcTub encoder through :class:`LocalContrastFrontEnd`.
    local_contrast_var_floor : float, optional
        The front end's variance floor.

    Notes
    -----
    Per sample, AcTub-only inputs take the AcTub early features; dual-stain
    inputs take the parent's ARL13B early features plus the gated fusion
    residual; ARL13B-only inputs take the parent's features unchanged. Adapters
    and the logit delta are scaled by ``ac_only + tanh(scale) * both``, so they
    act fully on AcTub-only inputs, start at zero on dual-stain inputs, and are
    off for inputs without AcTub.
    """

    def __init__(
        self,
        base_net_2ch: nn.Module,
        *,
        seg_only_forward: bool = False,
        use_local_contrast: bool = False,
        local_contrast_var_floor: float = LOCAL_CONTRAST_VAR_FLOOR,
    ) -> None:
        super().__init__(base_net_2ch, seg_only_forward=seg_only_forward)
        self.use_local_contrast = bool(use_local_contrast)
        self.local_contrast = (
            LocalContrastFrontEnd(var_floor=local_contrast_var_floor)
            if self.use_local_contrast
            else None
        )

        # Dedicated early encoder (stem + stages 0..n_early-1) for [DAPI, AcTub].
        self._n_early_stages = min(3, len(self.encoder.stages))
        stem_in = 4 if self.use_local_contrast else 2
        self.actub_stem = _replace_stem_in_channels(self.encoder.stem, stem_in)
        self.actub_stages = nn.ModuleList(
            [deepcopy(self.encoder.stages[i]) for i in range(self._n_early_stages)]
        )

        # Zero-initialized dual-stain fusion gates at the early stages.
        self.both_gates = nn.ModuleList(
            [DualStainGate(int(self.encoder.output_channels[i])) for i in range(self._n_early_stages)]
        )

        # Zero-initialized spatial residual adapters for deep encoder stages.
        self.enc_adapters = nn.ModuleDict()
        for idx in ENC_ADAPTER_STAGES:
            if idx < len(self.encoder.stages):
                ch = int(self.encoder.output_channels[idx])
                self.enc_adapters[str(idx)] = SpatialResidualAdapter(ch, bottleneck=32)

        # Zero-initialized spatial residual adapters for decoder stages.
        self.dec_adapters = nn.ModuleDict()
        for idx in DEC_ADAPTER_STAGES:
            if idx < len(self.decoder.seg_layers):
                ch = int(self.decoder.seg_layers[idx].in_channels)
                bn = 32 if ch >= 256 else 16
                self.dec_adapters[str(idx)] = SpatialResidualAdapter(ch, bottleneck=bn)

        # Zero-initialized finest-resolution segmentation logit delta for AcTub calibration.
        num_seg_classes = int(self.decoder.seg_layers[-1].out_channels)
        self.actub_seg_delta = nn.Conv2d(
            self.shared_feature_channels, num_seg_classes, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.actub_seg_delta.weight)
        nn.init.zeros_(self.actub_seg_delta.bias)
        self.both_seg_scale = nn.Parameter(torch.zeros(1))

        self.freeze_parent()

    def freeze_parent(self) -> None:
        """Freeze all parent weights so ARL13B-only inference cannot drift."""
        for module in (self.base_net, self.shared_norm, self.base_head, self.distance_head):
            for param in module.parameters():
                param.requires_grad_(False)

    def parent_state_snapshot(self) -> dict[str, torch.Tensor]:
        """Clone every frozen parent parameter and buffer for before/after immutability checks."""
        snap = {}
        for prefix, module in (
            ("base_net", self.base_net),
            ("shared_norm", self.shared_norm),
            ("base_head", self.base_head),
            ("distance_head", self.distance_head),
        ):
            for name, param in module.named_parameters():
                snap[f"{prefix}.{name}"] = param.detach().cpu().clone()
            for name, buf in module.named_buffers():
                snap[f"{prefix}.{name}"] = buf.detach().cpu().clone()
        return snap

    def load_parent_weights(self, parent_state: dict[str, torch.Tensor]) -> None:
        """Load 2-channel parent weights and mirror early encoder stages into the AcTub branch.

        The AcTub stem copies the parent stem (extra input channels of a
        widened first conv zeroed); the AcTub early stages copy the parent's.
        The parent is frozen again afterwards.

        Parameters
        ----------
        parent_state : dict[str, torch.Tensor]
            A ``ResEncAuxHeadsNet`` state dict of the 2-channel parent.

        Raises
        ------
        ValueError
            If ``parent_state`` has keys this network lacks, or lacks a parent
            key (``base_net.``, ``shared_norm.``, ``base_head.``,
            ``distance_head.``).
        """
        missing, unexpected = ResEncAuxHeadsNet.load_state_dict(self, parent_state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading parent weights: {unexpected[:5]}")
        parent_missing = [
            k
            for k in missing
            if k.startswith(("base_net.", "shared_norm.", "base_head.", "distance_head."))
        ]
        if parent_missing:
            raise ValueError(f"Missing parent keys: {parent_missing[:5]}")
        with torch.no_grad():
            p_stem = self.encoder.stem
            a_stem = self.actub_stem
            for p_blk, a_blk in zip(p_stem.convs, a_stem.convs, strict=True):
                if p_blk.conv.weight.shape == a_blk.conv.weight.shape:
                    a_blk.conv.weight.copy_(p_blk.conv.weight)
                else:
                    nn.init.zeros_(a_blk.conv.weight)
                    a_blk.conv.weight[:, : p_blk.conv.in_channels].copy_(p_blk.conv.weight)
                if p_blk.conv.bias is not None and a_blk.conv.bias is not None:
                    a_blk.conv.bias.copy_(p_blk.conv.bias)
                if getattr(p_blk, "norm", None) is not None and getattr(a_blk, "norm", None) is not None:
                    a_blk.norm.load_state_dict(p_blk.norm.state_dict(), strict=True)
            for i in range(self._n_early_stages):
                self.actub_stages[i].load_state_dict(
                    self.encoder.stages[i].state_dict(), strict=True
                )
        self.freeze_parent()

    def trainable_parameter_groups(self, *, early_lr: float, adapter_lr: float) -> list[dict]:
        """Separate pretrained AcTub early-encoder weights from zero-init adapters and gates.

        Returns
        -------
        list of dict
            Two optimizer parameter groups: ``actub_early`` (AcTub stem and
            early stages) at ``early_lr``, and ``adapters_and_gates`` (every
            other trainable parameter) at ``adapter_lr``.
        """
        early_params = list(self.actub_stem.parameters()) + list(self.actub_stages.parameters())
        early_ids = {id(p) for p in early_params}
        adapter_params = [p for p in self.parameters() if p.requires_grad and id(p) not in early_ids]
        return [
            {"params": early_params, "lr": float(early_lr), "group_name": "actub_early"},
            {"params": adapter_params, "lr": float(adapter_lr), "group_name": "adapters_and_gates"},
        ]

    def _encode_actub_early(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.use_local_contrast:
            assert self.local_contrast is not None
            x_ac = self.local_contrast(x[:, 0:1], x[:, 2:3])
        else:
            x_ac = torch.cat((x[:, 0:1], x[:, 2:3]), dim=1)
        h = self.actub_stem(x_ac)
        skips = []
        for stage in self.actub_stages:
            h = stage(h)
            skips.append(h)
        return skips

    def _encode_arl_early(self, x_2ch: torch.Tensor) -> list[torch.Tensor]:
        h = self.encoder.stem(x_2ch)
        skips = []
        for i in range(self._n_early_stages):
            h = self.encoder.stages[i](h)
            skips.append(h)
        return skips

    @torch.no_grad()
    def teacher_targets(self, x_2ch: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Run frozen parent on clean [DAPI, ARL13B] to obtain intermediate features and logits.

        Returns
        -------
        dict
            ``early_skips`` (the parent's early-stage features), ``seg`` (as in
            ``ResEncAuxHeadsNet.forward``) and ``base_heatmap``; computed
            without gradients.
        """
        arl_early = self._encode_arl_early(x_2ch)
        h = arl_early[-1]
        skips = list(arl_early)
        for i in range(self._n_early_stages, len(self.encoder.stages)):
            h = self.encoder.stages[i](h)
            skips.append(h)
        decoder = self.decoder
        lres = skips[-1]
        seg_outputs: list[torch.Tensor] = []
        final_feature = None
        n_stages = len(decoder.stages)
        for stage_index in range(n_stages):
            feature = decoder.transpconvs[stage_index](lres)
            feature = torch.cat((feature, skips[-(stage_index + 2)]), dim=1)
            feature = decoder.stages[stage_index](feature)
            if decoder.deep_supervision:
                seg_outputs.append(decoder.seg_layers[stage_index](feature))
            elif stage_index == (n_stages - 1):
                seg_outputs.append(decoder.seg_layers[-1](feature))
            if stage_index == (n_stages - 1):
                final_feature = feature
            lres = feature
        seg_outputs = seg_outputs[::-1]
        assert final_feature is not None
        shared = self._shared(final_feature)
        return {
            "early_skips": arl_early,
            "seg": seg_outputs if decoder.deep_supervision else seg_outputs[0],
            "base_heatmap": self.base_head(shared),
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_early_skips: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]] | torch.Tensor | list[torch.Tensor]:
        """Emit the parent's outputs for a ``[DAPI, ARL13B, AcTub]`` batch, AcTub-adapted where present.

        Returns the same structure as ``ResEncAuxHeadsNet.forward``; with
        ``return_early_skips`` the dict also carries ``early_skips``, the AcTub
        early-encoder features.

        Raises
        ------
        ValueError
            If ``x`` does not have exactly 3 channels.
        """
        if x.shape[1] != 3:
            raise ValueError(
                f"AcTubBranchNet expects 3 channels [DAPI, ARL13B, AcTub], got {x.shape[1]}"
            )

        # Stateless channel presence detection: absent slots are exact zero planes.
        has_arl = (x[:, 1].abs().amax(dim=(1, 2)) > 1e-6).view(-1, 1, 1, 1)
        has_ac = (x[:, 2].abs().amax(dim=(1, 2)) > 1e-6).view(-1, 1, 1, 1)

        # Fast exact-parent path when no sample in the batch supplies AcTub.
        if not bool(has_ac.any()) and not return_early_skips:
            return super().forward(x[:, :2])

        ac_only = has_ac & (~has_arl)
        both = has_ac & has_arl
        ac_only_f = ac_only.to(x.dtype)
        both_f = both.to(x.dtype)

        need_arl = bool(has_arl.any())
        if need_arl:
            with torch.no_grad():
                arl_early = self._encode_arl_early(x[:, :2])
        else:
            arl_early = None
        ac_early = self._encode_actub_early(x)

        skips: list[torch.Tensor] = []
        for i in range(self._n_early_stages):
            if not need_arl:
                feat = ac_early[i]
            else:
                assert arl_early is not None
                arl_i = arl_early[i]
                ac_i = ac_early[i]
                fused = arl_i + both_f.to(arl_i.dtype) * self.both_gates[i](arl_i, ac_i)
                feat = torch.where(ac_only, ac_i, fused)
            skips.append(feat)

        h = skips[-1]
        for i in range(self._n_early_stages, len(self.encoder.stages)):
            h = self.encoder.stages[i](h)
            key = str(i)
            if key in self.enc_adapters:
                h = self.enc_adapters[key](h, ac_only_f, both_f)
            skips.append(h)

        decoder = self.decoder
        lres_input = skips[-1]
        seg_outputs: list[torch.Tensor] = []
        final_feature: torch.Tensor | None = None
        n_stages = len(decoder.stages)
        for stage_index in range(n_stages):
            feature = decoder.transpconvs[stage_index](lres_input)
            feature = torch.cat((feature, skips[-(stage_index + 2)]), dim=1)
            feature = decoder.stages[stage_index](feature)
            key = str(stage_index)
            if key in self.dec_adapters:
                feature = self.dec_adapters[key](feature, ac_only_f, both_f)
            if decoder.deep_supervision:
                seg_out = decoder.seg_layers[stage_index](feature)
                if stage_index == (n_stages - 1):
                    seg_gate = ac_only_f + torch.tanh(self.both_seg_scale) * both_f
                    seg_out = seg_out + seg_gate.to(seg_out.dtype) * self.actub_seg_delta(feature)
                seg_outputs.append(seg_out)
            elif stage_index == (n_stages - 1):
                seg_out = decoder.seg_layers[-1](feature)
                seg_gate = ac_only_f + torch.tanh(self.both_seg_scale) * both_f
                seg_out = seg_out + seg_gate.to(seg_out.dtype) * self.actub_seg_delta(feature)
                seg_outputs.append(seg_out)
            if stage_index == (n_stages - 1):
                final_feature = feature
            lres_input = feature

        seg_outputs = seg_outputs[::-1]
        seg: torch.Tensor | list[torch.Tensor] = (
            seg_outputs if decoder.deep_supervision else seg_outputs[0]
        )

        if self.seg_only_forward:
            return seg

        assert final_feature is not None
        shared = self._shared(final_feature)
        out: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "seg": seg,
            "base_heatmap": self.base_head(shared),
            "nucleus_distance": self.distance_head(shared),
        }
        if return_early_skips:
            out["early_skips"] = ac_early
        return out


def build_actub_branch_network(
    plans_manager,
    configuration_manager,
    num_input_channels: int,
    num_output_channels: int,
    enable_deep_supervision: bool = True,
    *,
    use_local_contrast: bool = False,
    local_contrast_var_floor: float = LOCAL_CONTRAST_VAR_FLOOR,
) -> AcTubBranchNet:
    """Build the 2-channel parent ResEnc backbone and wrap it with the 3-slot AcTub branch.

    Parameters
    ----------
    plans_manager
        Accepted for nnU-Net's network factory interface. Unused here.
    configuration_manager
        Supplies the parent architecture and its initialization arguments.
    num_input_channels : int
        Must be 3 for DAPI, ARL13B and AcTub, in that order.
    num_output_channels : int
        Number of segmentation output channels.
    enable_deep_supervision : bool, optional
        Enable deep supervision during training. Turning it off selects
        segmentation-only output.
    use_local_contrast : bool, optional
        Process AcTub with :class:`LocalContrastFrontEnd` before encoding.
    local_contrast_var_floor : float, optional
        Variance floor for the local contrast calculation.

    Returns
    -------
    AcTubBranchNet
        A three-channel network built around the two-channel parent.

    Raises
    ------
    ValueError
        If ``num_input_channels`` is not 3.
    """
    if num_input_channels != 3:
        raise ValueError(
            "AcTubBranchNet requires 3 input channels [DAPI, ARL13B, AcTub], "
            f"got {num_input_channels}"
        )
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    base_2ch = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        2,
        num_output_channels,
        allow_init=True,
        deep_supervision=enable_deep_supervision,
    )
    return AcTubBranchNet(
        base_2ch,
        seg_only_forward=not enable_deep_supervision,
        use_local_contrast=use_local_contrast,
        local_contrast_var_floor=local_contrast_var_floor,
    )
