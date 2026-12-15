"""Shared-trunk ``PlainConvUNet`` cilium network with five 1x1 output heads.

Takes 3-channel ``(dapi, arl13b, nucleus_prior)`` (or 4-channel) input and outputs
``seg``, ``assign_offset`` ``(drow, dcol)``, ``assign_orphan``, ``base_heatmap``, and
``nucleus_distance`` from a normalized LeakyReLU shared feature map.
``deep_supervision`` defaults to ``False`` and applies to ``seg`` only (returning a
highest-resolution-first list when enabled).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ciliascope.inference.legacy_runners.architectures.unet import PlainConvUNet


class ConditionedCiliumNet(nn.Module):
    """Shared ``PlainConvUNet`` trunk with ``seg``, ``assign_offset``,
    ``assign_orphan``, ``base_heatmap``, and ``nucleus_distance`` 1x1 heads.
    ``shared_feature_channels`` defaults to ``base_features``. ``deep_supervision``
    starts ``False``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        num_stages: int = 5,
        *,
        base_features: int = 32,
        max_features: int = 512,
        shared_feature_channels: int | None = None,
        assign_channels: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.assign_channels = assign_channels
        shared = base_features if shared_feature_channels is None else shared_feature_channels
        self.shared_feature_channels = shared

        # The trunk's final convolution emits the shared feature map the
        # heads read; ``num_classes`` on the trunk is repurposed as that
        # feature width. The trunk is built deep-supervision-capable so its
        # decoder carries a projection conv at every resolution; the runtime
        # flag below gates whether forward returns that pyramid.
        self.trunk = PlainConvUNet(
            in_channels=in_channels,
            num_classes=shared,
            num_stages=num_stages,
            base_features=base_features,
            max_features=max_features,
            deep_supervision=True,
        )
        # Default to a single full-resolution output: a freshly constructed
        # model and the inference cascade get one shared feature map and one
        # seg tensor. Training sets ``deep_supervision = True``.
        self.deep_supervision = False
        # Normalize + activate the shared projection so it is a genuine
        # nonlinear representation rather than a redundant linear layer, and
        # so every head is a nonlinear readout of one shared map.
        self.shared_norm = nn.InstanceNorm2d(shared, eps=1e-5, affine=True)
        self.shared_activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.seg_head = nn.Conv2d(shared, num_classes, kernel_size=1)
        self.assign_head = nn.Conv2d(shared, assign_channels, kernel_size=1)
        self.orphan_head = nn.Conv2d(shared, 1, kernel_size=1)
        self.base_head = nn.Conv2d(shared, 1, kernel_size=1)
        self.distance_head = nn.Conv2d(shared, 1, kernel_size=1)

    @property
    def downsampling_factor(self) -> int:
        """Spatial divisibility factor inherited from the shared trunk."""
        return self.trunk.downsampling_factor

    @property
    def deep_supervision(self) -> bool:
        """Whether ``forward`` emits the segmentation pyramid (a list)."""
        return bool(self.trunk.network.decoder.deep_supervision)

    @deep_supervision.setter
    def deep_supervision(self, value: bool) -> None:
        self.trunk.network.decoder.deep_supervision = bool(value)

    def _shared(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.shared_activation(self.shared_norm(feature_map))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        trunk_out = self.trunk(x)
        if isinstance(trunk_out, list):
            # Deep supervision on: a shared feature map per decoder
            # resolution, highest first. The seg head reads every level; the
            # auxiliary heads read only the full-resolution map.
            shared_maps = [self._shared(feature_map) for feature_map in trunk_out]
            full = shared_maps[0]
            seg: torch.Tensor | list[torch.Tensor] = [
                self.seg_head(feature_map) for feature_map in shared_maps
            ]
        else:
            full = self._shared(trunk_out)
            seg = self.seg_head(full)
        return {
            "seg": seg,
            "assign_offset": self.assign_head(full),
            "assign_orphan": self.orphan_head(full),
            "base_heatmap": self.base_head(full),
            "nucleus_distance": self.distance_head(full),
        }


def load_conditioned_cilium_weights(
    model: "ConditionedCiliumNet",
    weights_path: str | Path,
) -> None:
    """Strictly load ``.safetensors`` weights into ``model`` in place. Uses
    ``load_state_dict`` when keys match exactly and falls back to
    ``safetensors.torch.load_model`` for deduplicated aliased trunk weights. It
    raises ``RuntimeError`` on key or shape mismatch.
    """

    from safetensors.torch import load_file, load_model

    path = str(weights_path)
    state = load_file(path, device="cpu")
    if set(state) == set(model.state_dict()):
        model.load_state_dict(state, strict=True)
        return
    load_model(model, path, strict=True)
