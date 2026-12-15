"""Plain 2D U-Net built from dynamic-network-architectures blocks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.unet import PlainConvUNet as UpstreamPlainConvUNet


class PlainConvUNet(nn.Module):
    """2D ``PlainConvUNet`` wrapper with 3x3 convs, two convs/stage, stride-1 first
    stage then stride-2 halving, ``InstanceNorm2d``, and ``LeakyReLU(0.01)``.

    Doubles stage widths from ``base_features`` up to ``max_features``. Raises
    ``ValueError`` if ``num_stages < 2``.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_stages: int = 5,
        base_features: int = 32,
        max_features: int = 512,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        if num_stages < 2:
            raise ValueError(f"num_stages must be >= 2, got {num_stages}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.base_features = base_features
        self.max_features = max_features
        self.deep_supervision = deep_supervision

        features_per_stage = _features_per_stage(
            num_stages=num_stages,
            base_features=base_features,
            max_features=max_features,
        )
        # The first stage keeps full resolution; every later stage halves it, so
        # the per-stage strides product gives the total downsampling factor the
        # input must be divisible by (see ``downsampling_factor``).
        self.strides = [1] + [2] * (num_stages - 1)
        self.network = UpstreamPlainConvUNet(
            input_channels=in_channels,
            n_stages=num_stages,
            features_per_stage=features_per_stage,
            conv_op=nn.Conv2d,
            kernel_sizes=3,
            strides=self.strides,
            n_conv_per_stage=2,
            num_classes=num_classes,
            n_conv_per_stage_decoder=2,
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"negative_slope": 0.01, "inplace": True},
            deep_supervision=deep_supervision,
        )
        self.network.apply(self.network.initialize)

        # Aliases onto the upstream encoder stages and segmentation heads.
        # Assigning a module registers it, so saved state dicts carry these
        # keys as well as the ``network.`` ones and existing checkpoints
        # expect both.
        self.encoder_stages = self.network.encoder.stages
        self.seg_heads = self.network.decoder.seg_layers

    @property
    def downsampling_factor(self) -> int:
        """Product of per-stage strides that input spatial dimensions must be divisible
        by.
        """
        factor = 1
        for stride in self.strides:
            factor *= int(stride)
        return factor

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        return self.network(x)


def _features_per_stage(
    *,
    num_stages: int,
    base_features: int,
    max_features: int,
) -> Sequence[int]:
    return [min(max_features, base_features * (2**stage)) for stage in range(num_stages)]
