"""Channel-selective photometric intensity augmentations for nnU-Net trainers.

Multi-channel inputs in CiliaSCOPE mix fluorescence image planes (``dapi``,
``arl13b``, ``pericentrin``, etc.) with derived geometric or indicator planes
(``noNorm`` nucleus-distance priors, binary ``pericentrin_present`` masks, and
stacked offline teacher logits). Applying photometric noise, blur, brightness,
contrast, low-resolution simulation, or gamma transforms to derived geometric or
indicator channels corrupts their physical scale and meaning.

This module wraps nnU-Net v2's standard photometric augmentation pipeline so
intensity transforms operate strictly on the selected fluorescence channel
indices and leave every other channel byte-identical.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform

#: Channel names that represent derived geometric or binary indicator channels
#: rather than raw fluorescence microscopy planes.
_NON_FLUORESCENCE_NAMES: frozenset[str] = frozenset(
    {
        "nonorm",
        "derived-prior",
        "pericentrin_present",
        "pericentrin-present",
    }
)

_PHOTOMETRIC_TRANSFORM_TYPES = (
    GaussianNoiseTransform,
    GaussianBlurTransform,
    MultiplicativeBrightnessTransform,
    ContrastTransform,
    SimulateLowResolutionTransform,
    GammaTransform,
)


def is_fluorescence_channel_name(channel_name: str) -> bool:
    """Return True when ``channel_name`` names a fluorescence microscopy plane.

    Parameters
    ----------
    channel_name : str
        A value from nnU-Net's ``dataset.json`` ``channel_names``. Compared after
        ``strip()`` and ``casefold()``.

    Returns
    -------
    bool
        False for ``noNorm``, ``derived-prior``, ``pericentrin_present``,
        ``pericentrin-present`` and any name starting ``derived-`` or
        ``derived_``; True for every other name.
    """
    normalized = str(channel_name).strip().casefold()
    if normalized in _NON_FLUORESCENCE_NAMES:
        return False
    if normalized.startswith("derived-") or normalized.startswith("derived_"):
        return False
    return True


def fluorescence_channel_indices(
    dataset_json: Mapping[str, object] | None,
    num_input_channels: int,
) -> tuple[int, ...]:
    """Return the indices in ``0..num_input_channels-1`` that carry fluorescence data.

    Parameters
    ----------
    dataset_json : Mapping[str, object] or None
        nnU-Net's ``dataset.json`` contents. Its ``channel_names`` maps the
        channel index, as a string, to a name.
    num_input_channels : int
        Number of network input channels. A plane stacked beyond this count
        (teacher logits, indicator channels) is never returned.

    Returns
    -------
    tuple of int
        Every index whose name :func:`is_fluorescence_channel_name` accepts, or
        that has no name. All indices when ``dataset_json`` is None or has no
        ``channel_names`` mapping.

    Raises
    ------
    ValueError
        If ``num_input_channels`` is negative.
    """
    n_channels = int(num_input_channels)
    if n_channels < 0:
        raise ValueError(f"num_input_channels must be non-negative, got {num_input_channels!r}")
    if dataset_json is None:
        return tuple(range(n_channels))
    raw_names = dataset_json.get("channel_names")
    if not isinstance(raw_names, Mapping):
        return tuple(range(n_channels))
    indices: list[int] = []
    for idx in range(n_channels):
        name = raw_names.get(str(idx))
        if name is None or is_fluorescence_channel_name(str(name)):
            indices.append(idx)
    return tuple(indices)


class ChannelSelectiveTransform(BasicTransform):
    """Apply an image transform to a fixed subset of channels, leaving others byte-identical.

    The selected channels are copied out (in the order given, duplicates
    dropped), transformed together, and written back into a copy of the image.
    Indices at or beyond the image's channel count are ignored; when every
    channel is selected in order, the transform runs on the whole image.

    Parameters
    ----------
    transform : BasicTransform
        The transform to apply; it receives ``image=`` only, so segmentation and
        other keys are untouched.
    channel_indices : Sequence[int]
        Channel indices along axis 0 of ``data_dict["image"]``.

    Attributes
    ----------
    transform : BasicTransform
        The wrapped transform.
    channel_indices : tuple of int
        The de-duplicated indices.

    Raises
    ------
    ValueError
        If an index is negative.
    """

    def __init__(
        self,
        transform: BasicTransform,
        *,
        channel_indices: Sequence[int],
    ) -> None:
        super().__init__()
        self.transform = transform
        unique: list[int] = []
        seen: set[int] = set()
        for raw_idx in channel_indices:
            idx = int(raw_idx)
            if idx < 0:
                raise ValueError(f"channel index must be non-negative, got {idx}")
            if idx not in seen:
                seen.add(idx)
                unique.append(idx)
        self.channel_indices: tuple[int, ...] = tuple(unique)

    def apply(self, data_dict: dict, **params) -> dict:
        """Transform the selected channels of ``data_dict["image"]``; a dict without an image passes through."""
        if not self.channel_indices:
            return data_dict
        image = data_dict.get("image")
        if image is None:
            return data_dict
        n_channels = int(image.shape[0])
        selected = [idx for idx in self.channel_indices if idx < n_channels]
        if not selected:
            return data_dict
        if len(selected) == n_channels and selected == list(range(n_channels)):
            transformed = self.transform(image=image)
            data_dict["image"] = transformed["image"]
            return data_dict
        index_tensor = torch.as_tensor(selected, dtype=torch.long, device=image.device)
        sub_image = image.index_select(0, index_tensor).clone()
        transformed_sub = self.transform(image=sub_image)["image"]
        out = image.clone()
        out.index_copy_(0, index_tensor, transformed_sub)
        data_dict["image"] = out
        return data_dict


def build_nnunet_photometric_transforms(
    channel_indices: Sequence[int] | None = None,
    *,
    ignore_axes: tuple[int, ...] | None = None,
) -> BasicTransform:
    """Build nnU-Net v2.8.0's photometric pipeline, optionally restricted to ``channel_indices``.

    The steps and their probabilities are those of upstream
    ``nnUNetTrainer.get_training_transforms``: Gaussian noise (variance 0 to
    0.1, p = 0.1), Gaussian blur (sigma 0.5 to 1.0, p = 0.2), multiplicative
    brightness (0.75 to 1.25, p = 0.15), contrast (0.75 to 1.25, p = 0.15),
    simulated low resolution (scale 0.5 to 1, p = 0.25), inverted gamma (0.7 to
    1.5, p = 0.1) and gamma (0.7 to 1.5, p = 0.3).

    Parameters
    ----------
    channel_indices : Sequence[int] or None, optional
        Channels the pipeline acts on; None applies it to every channel.
    ignore_axes : tuple of int or None, optional
        Passed to ``SimulateLowResolutionTransform``.

    Returns
    -------
    BasicTransform
        A ``ComposeTransforms``, wrapped in :class:`ChannelSelectiveTransform`
        when ``channel_indices`` is given.
    """
    transforms: list[BasicTransform] = [
        RandomTransform(
            GaussianNoiseTransform(
                noise_variance=(0, 0.1),
                p_per_channel=1,
                synchronize_channels=True,
            ),
            apply_probability=0.1,
        ),
        RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.0),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5,
                benchmark=True,
            ),
            apply_probability=0.2,
        ),
        RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            SimulateLowResolutionTransform(
                scale=(0.5, 1),
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=ignore_axes,
                allowed_channels=None,
                p_per_channel=0.5,
            ),
            apply_probability=0.25,
        ),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.1,
        ),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.3,
        ),
    ]
    composed = ComposeTransforms(transforms)
    if channel_indices is None:
        return composed
    return ChannelSelectiveTransform(composed, channel_indices=channel_indices)


def _is_photometric_transform(transform: BasicTransform) -> bool:
    if isinstance(transform, _PHOTOMETRIC_TRANSFORM_TYPES):
        return True
    if isinstance(transform, RandomTransform):
        return isinstance(transform.transform, _PHOTOMETRIC_TRANSFORM_TYPES)
    return False


def restrict_photometric_transforms_to_channels(
    composed: ComposeTransforms,
    channel_indices: Sequence[int],
) -> ComposeTransforms:
    """Wrap photometric steps in a stock nnU-Net ``ComposeTransforms`` to touch only ``channel_indices``.

    Parameters
    ----------
    composed : ComposeTransforms
        The training pipeline. Only its top-level steps are inspected; a step
        is photometric when it is, or is a ``RandomTransform`` around, one of
        Gaussian noise, Gaussian blur, multiplicative brightness, contrast,
        simulated low resolution or gamma.
    channel_indices : Sequence[int]
        Channels the photometric steps may change.

    Returns
    -------
    ComposeTransforms
        A new pipeline with each photometric step wrapped in
        :class:`ChannelSelectiveTransform` and every other step unchanged.

    Notes
    -----
    Spatial and mirroring transforms remain global across all channels, so
    derived geometric priors stay aligned with the fluorescence channels while
    their exact physical values are untouched by the intensity steps.
    """
    indices = tuple(int(i) for i in channel_indices)
    wrapped: list[BasicTransform] = []
    for transform in composed.transforms:
        if _is_photometric_transform(transform):
            wrapped.append(ChannelSelectiveTransform(transform, channel_indices=indices))
        else:
            wrapped.append(transform)
    return ComposeTransforms(wrapped)


__all__ = [
    "ChannelSelectiveTransform",
    "build_nnunet_photometric_transforms",
    "fluorescence_channel_indices",
    "is_fluorescence_channel_name",
    "restrict_photometric_transforms_to_channels",
]
