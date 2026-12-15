"""Multi-head wrapper over an nnU-Net ResEnc network.

A cilium segmentation network can also learn, off the same decoder, which end of
each cilium is the base. Two heads sit beside the segmentation output: a
base-endpoint logit, read by the whole-image scorer
(``ConditionedValidationScorer``) at each cilium's two centerline endpoints, and
a nucleus signed-distance regression.

This module wraps an already-constructed ``ResidualEncoderUNet`` (nnU-Net's ResEnc
architecture) rather than reimplementing it, so the encoder, decoder, and
deep-supervision behaviour are exactly nnU-Net's. Two design choices matter:

* **Segmentation stays native.** The segmentation output is produced by the base
  decoder's own ``seg_layers`` on the raw decoder feature, untouched. The
  auxiliary heads read a *separately* normalized-and-activated copy of the
  decoder's full-resolution feature. So the segmentation logits are elementwise
  identical to what the unwrapped ResEnc network produces, and a comparison of
  core segmentation against a segmentation-only network is not confounded by
  the heads -- the only architectural difference is the presence of the
  additive heads.

* **The auxiliary heads read the finest feature only.** Deep supervision applies to
  segmentation alone (nnU-Net's convention); the heads always read the
  full-resolution decoder feature. The shared feature is passed through an
  instance-norm and a leaky ReLU before the heads so each head is a nonlinear
  readout of a genuine shared representation, the same head construction as
  ``ConditionedCiliumNet``.

The heads and the shared norm are 2D operators, so the wrapper serves nnU-Net's
``2d`` configuration only.
"""

from __future__ import annotations

import torch
import torch.nn as nn

#: The output-dict keys, fixed by the scorer's input contract.
AUX_HEAD_KEYS: tuple[str, ...] = (
    "seg",
    "base_heatmap",
    "nucleus_distance",
)


class ResEncAuxHeadsNet(nn.Module):
    """Wrap a ResEnc network so ``forward`` emits segmentation plus two heads.

    Parameters
    ----------
    base_net : nn.Module
        A constructed nnU-Net ResEnc network exposing ``encoder`` and a
        ``decoder`` whose ``forward`` walks ``transpconvs``/``stages``/``seg_layers``
        in the standard nnU-Net order (both ``UNetDecoder`` and ``UNetResDecoder``
        do).
    seg_only_forward : bool, optional
        Build an inference network whose ``forward`` returns just the
        segmentation output rather than the multi-head dict, for nnU-Net's
        segmentation predictor.

    Attributes
    ----------
    shared_feature_channels : int
        Width of the decoder's final full-resolution feature, the encoder's
        finest stage width; the heads read this feature.
    shared_norm : nn.InstanceNorm2d
        Affine instance norm (eps 1e-5) on the shared feature.
    shared_activation : nn.LeakyReLU
        Leaky ReLU, negative slope 0.01.
    base_head, distance_head : nn.Conv2d
        1x1 convolutions to one channel each.

    Raises
    ------
    TypeError
        If ``base_net`` lacks ``encoder`` or ``decoder``, or the decoder lacks
        ``stages``, ``transpconvs``, ``seg_layers`` or ``deep_supervision``.
    """

    def __init__(
        self,
        base_net: nn.Module,
        *,
        seg_only_forward: bool = False,
    ) -> None:
        super().__init__()
        if not (hasattr(base_net, "encoder") and hasattr(base_net, "decoder")):
            raise TypeError("base_net must expose an nnU-Net-style encoder and decoder")
        decoder = base_net.decoder
        for attribute in ("stages", "transpconvs", "seg_layers", "deep_supervision"):
            if not hasattr(decoder, attribute):
                raise TypeError(
                    f"base_net.decoder is missing '{attribute}'; expected an nnU-Net decoder"
                )

        self.base_net = base_net
        # When built for inference, ``forward`` returns just the segmentation output
        # instead of the multi-head dict (see the forward docstring). The auxiliary
        # head submodules are still constructed either way, so a checkpoint trained
        # with the heads loads unchanged into an inference-built network.
        self.seg_only_forward = bool(seg_only_forward)
        # The heads read the decoder's finest-resolution feature. That feature has
        # the encoder's first (highest-resolution) stage width, which is also the
        # channel count the decoder's last stage emits before its seg conv.
        shared = int(base_net.encoder.output_channels[0])
        self.shared_feature_channels = shared

        self.shared_norm = nn.InstanceNorm2d(shared, eps=1e-5, affine=True)
        self.shared_activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.base_head = nn.Conv2d(shared, 1, kernel_size=1)
        self.distance_head = nn.Conv2d(shared, 1, kernel_size=1)

    @property
    def downsampling_factor(self) -> int:
        """Spatial divisibility a whole-image forward must satisfy.

        The product of the encoder's per-stage strides: a whole-image input must be
        padded up to a multiple of it so every decoder feature map lines up with its
        encoder skip. Computed from the strides so it tracks the plan-configured
        depth rather than a hardcoded assumption; isotropic in the 2D configuration.
        """
        factor = 1
        for stride in self.base_net.encoder.strides:
            step = stride[0] if isinstance(stride, (tuple, list)) else stride
            factor *= int(step)
        return factor

    @property
    def encoder(self) -> nn.Module:
        """The wrapped network's encoder."""
        return self.base_net.encoder

    @property
    def decoder(self) -> nn.Module:
        """The wrapped network's decoder."""
        return self.base_net.decoder

    @property
    def deep_supervision(self) -> bool:
        """Whether ``forward`` emits the segmentation pyramid (a list)."""
        return bool(self.decoder.deep_supervision)

    @deep_supervision.setter
    def deep_supervision(self, value: bool) -> None:
        self.decoder.deep_supervision = bool(value)

    def _shared(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.shared_activation(self.shared_norm(feature_map))

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor | list[torch.Tensor]] | torch.Tensor | list[torch.Tensor]:
        """Emit the multi-head dict, or just the segmentation output at inference.

        Returns
        -------
        dict or torch.Tensor or list of torch.Tensor
            With ``seg_only_forward`` off: ``{"seg", "base_heatmap",
            "nucleus_distance"}``, where ``seg`` is a list of logits from highest
            to lowest resolution under deep supervision and a single tensor
            otherwise, and each head is a ``(B, 1, H, W)`` map at full
            resolution. With ``seg_only_forward`` on: ``seg`` alone.

        Notes
        -----
        During training and validation the network returns the three-key dict so the
        compound objective and the whole-image auxiliary scorer can read every head.
        nnU-Net's sliding-window predictor, by contrast, calls the network directly
        and consumes a plain segmentation output, not a dict -- indexing a dict there
        raises ``KeyError``. The predictor is the one caller that builds the network
        with ``enable_deep_supervision=False``, so a network constructed that way
        (``seg_only_forward``) returns just the segmentation logits, letting the same
        trained aux checkpoint be scored through the ordinary segmentation predictor.
        """
        decoder = self.decoder
        skips = self.encoder(x)

        # Replicate nnU-Net's decoder forward exactly, but keep the final
        # full-resolution feature so the auxiliary heads can read it. Using the
        # base decoder's own modules in the same order makes the segmentation
        # output identical to base_net(x).
        lres_input = skips[-1]
        seg_outputs: list[torch.Tensor] = []
        final_feature: torch.Tensor | None = None
        n_stages = len(decoder.stages)
        for stage_index in range(n_stages):
            feature = decoder.transpconvs[stage_index](lres_input)
            feature = torch.cat((feature, skips[-(stage_index + 2)]), dim=1)
            feature = decoder.stages[stage_index](feature)
            if decoder.deep_supervision:
                seg_outputs.append(decoder.seg_layers[stage_index](feature))
            elif stage_index == (n_stages - 1):
                seg_outputs.append(decoder.seg_layers[-1](feature))
            if stage_index == (n_stages - 1):
                final_feature = feature
            lres_input = feature

        # Highest-resolution segmentation first, matching nnU-Net.
        seg_outputs = seg_outputs[::-1]
        seg: torch.Tensor | list[torch.Tensor] = seg_outputs if decoder.deep_supervision else seg_outputs[0]

        if self.seg_only_forward:
            # Sliding-window path: return the bare segmentation output nnU-Net's
            # predictor expects. A runner that reads a trained head switches
            # this off for one whole-image forward of the same weights.
            return seg

        assert final_feature is not None  # n_stages >= 1 for any real decoder
        shared = self._shared(final_feature)
        return {
            "seg": seg,
            "base_heatmap": self.base_head(shared),
            "nucleus_distance": self.distance_head(shared),
        }


def build_aux_heads_network(
    plans_manager,
    configuration_manager,
    num_input_channels: int,
    num_output_channels: int,
    enable_deep_supervision: bool = True,
) -> ResEncAuxHeadsNet:
    """Build the plan-configured ResEnc network and wrap it with the aux heads.

    This mirrors nnU-Net's ``build_network_architecture`` signature so the
    ``nnUNetTrainerAuxHeads`` trainer stays a thin shell: it calls this factory and
    the numerical wiring lives here in the headless core. The base network is
    exactly the network the plans configure (``network_arch_class_name`` and its
    init kwargs, built by nnU-Net's ``get_network_from_plans``), so the
    segmentation branch is identical to a segmentation-only model's; the wrapper
    adds the two auxiliary heads.

    Parameters
    ----------
    plans_manager
        nnU-Net's plans manager (unused; part of the signature nnU-Net calls).
    configuration_manager
        nnU-Net's configuration manager, which names the network class.
    num_input_channels : int
        Network input channels.
    num_output_channels : int
        Segmentation output channels.
    enable_deep_supervision : bool, optional
        ``True`` for the training network; ``False`` only when nnU-Net's
        predictor rebuilds the network for inference.

    Returns
    -------
    ResEncAuxHeadsNet
        The wrapped network, in segmentation-only mode when deep supervision is
        off.

    Notes
    -----
    In the inference case the wrapper is put in segmentation-only mode so
    ``forward`` returns the plain segmentation output the sliding-window
    predictor consumes, which lets the trained aux checkpoint be scored through
    the ordinary segmentation benchmark. The heads are still built and loaded;
    the nnU-Net cilium runner turns ``seg_only_forward`` off to read a supervised
    head from a whole-image forward.
    """
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    base_net = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        allow_init=True,
        deep_supervision=enable_deep_supervision,
    )
    return ResEncAuxHeadsNet(base_net, seg_only_forward=not enable_deep_supervision)
