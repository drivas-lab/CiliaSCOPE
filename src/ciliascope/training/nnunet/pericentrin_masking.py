"""Masked-input policies for training with a privileged pericentrin plane.

The pericentrin plane marks the cilium base. A masked-input model trains a network on
the three-channel ``(dapi, arl13b, pericentrin)`` export, withholds the pericentrin
plane from a fraction of training samples, and withholds it from every image at
validation and inference, so the inference contract is two-channel-equivalent. How a
withheld plane is represented, and at what rate it is withheld during training, is
the policy. Two policies exist, one per masked-input trainer, and every function
here takes the policy as a required argument so no caller inherits one:

* :data:`ZERO_FILL_POLICY`, trained by ``nnUNetTrainerPericentrinMaskedInput``: the
  network reads three channels, and a withheld pericentrin plane is filled with zero
  in the preprocessed (normalised) space. The withholding probability is ``0.25``,
  the ``dropout_probability`` of the conditioned cilium model's
  privileged-pericentrin training under its ``optional_zero_fill`` policy, so the
  two models share one schedule.

* :data:`DARK_FILL_PRESENCE_POLICY`, trained by
  ``nnUNetTrainerPericentrinMaskedInputPresence``: a withheld plane is filled with
  that plane's 1st percentile in normalised space (``-1.0`` when the plane is absent
  or constant), the dark-background level, rather than zero, which sits at the
  normalised mean above dark background; a fourth binary ``pericentrin_present``
  channel (``1.0`` kept, ``0.0`` withheld) is appended after the three exported
  channels, so the network reads four. The withholding probability is ``0.60``.

Under either policy the absent plane follows one rule at both times: training-time
withholding and validation/inference withholding call the same fill for the same
policy, so the network never sees one kind of "absent" signal in training and
another at inference. The zero fill is the same value everywhere; the dark fill is
the 1st percentile of the plane it replaces, which in training is the augmented
patch and at validation and inference the whole image, so its value can differ
between the two.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

#: The pericentrin plane is the third input channel: ``(dapi, arl13b, pericentrin)``.
PERICENTRIN_CHANNEL_INDEX: int = 2

#: Index of the appended binary ``pericentrin_present`` channel, under a policy
#: that appends one.
PERICENTRIN_PRESENT_CHANNEL_INDEX: int = 3

#: A withheld plane filled with zero in the preprocessed (normalised) space.
ABSENT_FILL_ZERO: str = "zero"
#: A withheld plane filled with its own dark-background level.
ABSENT_FILL_DARK_BACKGROUND: str = "dark_background"
ABSENT_FILLS: tuple[str, ...] = (ABSENT_FILL_ZERO, ABSENT_FILL_DARK_BACKGROUND)

#: Dark-background level in normalised space when no pericentrin plane is available
#: (an off-slide two-channel input whose pericentrin slot is NaN) or the plane is
#: constant.
DEFAULT_DARK_BACKGROUND_FILL: float = -1.0

#: Percentile used to estimate a normalised pericentrin plane's dark-background level.
DARK_BACKGROUND_PERCENTILE: float = 1.0

#: The exported channels every masked-input trainer trains on.
_EXPORTED_CHANNELS = 3


def _validate_probability(probability: float) -> float:
    value = float(probability)
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"pericentrin dropout probability must be in [0, 1], got {probability!r}"
        )
    return value


@dataclass(frozen=True)
class PericentrinMaskingPolicy:
    """How a masked-input trainer withholds the pericentrin plane.

    Attributes
    ----------
    mode : str
        The label the policy is recorded under.
    withholding_probability : float
        The per-sample Bernoulli rate at which training withholds the plane, in
        [0, 1].
    absent_fill : str
        :data:`ABSENT_FILL_ZERO` or :data:`ABSENT_FILL_DARK_BACKGROUND`.
    presence_channel : bool
        Append the binary ``pericentrin_present`` channel, making the network
        read four channels instead of three.
    schedule_source : str or None
        Where the rate comes from, recorded verbatim when present.

    Raises
    ------
    ValueError
        At construction, if the probability is outside [0, 1] or the fill is
        unknown.
    """

    mode: str
    withholding_probability: float
    absent_fill: str
    presence_channel: bool
    schedule_source: str | None = None

    def __post_init__(self) -> None:
        _validate_probability(self.withholding_probability)
        if self.absent_fill not in ABSENT_FILLS:
            raise ValueError(
                f"absent_fill must be one of {list(ABSENT_FILLS)}, got {self.absent_fill!r}"
            )

    @property
    def network_input_channels(self) -> int:
        """The channels the network reads: the three exported, plus the indicator if any."""
        return _EXPORTED_CHANNELS + (1 if self.presence_channel else 0)

    def with_withholding_probability(self, probability: float) -> PericentrinMaskingPolicy:
        """The same policy at another training withholding rate."""
        return replace(self, withholding_probability=_validate_probability(probability))


ZERO_FILL_POLICY = PericentrinMaskingPolicy(
    mode="optional_zero_fill",
    withholding_probability=0.25,
    absent_fill=ABSENT_FILL_ZERO,
    presence_channel=False,
    # Recorded verbatim in trained-artifact metadata; rewording it would make
    # records of the same schedule compare unequal.
    schedule_source=(
        "ported from the retired conditioned stack's privileged-arm "
        "pericentrin_channel_policy.dropout_probability (optional_zero_fill, 0.25)"
    ),
)

DARK_FILL_PRESENCE_POLICY = PericentrinMaskingPolicy(
    mode="optional_dark_fill_with_indicator",
    withholding_probability=0.60,
    absent_fill=ABSENT_FILL_DARK_BACKGROUND,
    presence_channel=True,
)


def _require_pericentrin_plane(data: np.ndarray, channel_index: int) -> None:
    if data.ndim < 2:
        raise ValueError(
            "pericentrin masking expects a batched (B, C, ...) array with a channel "
            f"axis; got shape {data.shape}"
        )
    if channel_index >= data.shape[1]:
        raise ValueError(
            f"pericentrin plane at channel index {channel_index} is absent from a "
            f"{data.shape[1]}-channel input; the masked-input arm requires the "
            "three-channel (dapi, arl13b, pericentrin) export"
        )


def dark_background_fill_value(plane: np.ndarray) -> float:
    """Dark-background fill level for one pericentrin plane.

    Parameters
    ----------
    plane : np.ndarray
        One normalised plane, any shape; non-finite values are ignored.

    Returns
    -------
    float
        The plane's 1st percentile (NumPy's default linear interpolation) over
        its finite values when they vary; :data:`DEFAULT_DARK_BACKGROUND_FILL`
        (-1.0) when the plane has no finite value (missing, all NaN) or its
        finite values have zero standard deviation.
    """
    arr = np.asarray(plane, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or float(np.std(finite)) == 0.0:
        return float(DEFAULT_DARK_BACKGROUND_FILL)
    return float(np.percentile(finite, DARK_BACKGROUND_PERCENTILE))


def absent_plane_fill_value(plane: np.ndarray, *, policy: PericentrinMaskingPolicy) -> float:
    """The value ``policy`` writes over a withheld pericentrin ``plane``.

    Parameters
    ----------
    plane : np.ndarray
        Pericentrin intensities for one image.
    policy : PericentrinMaskingPolicy
        Selects zero or dark-background fill.

    Returns
    -------
    float
        0.0 under the zero fill; :func:`dark_background_fill_value` of ``plane``
        under the dark-background fill.
    """
    if policy.absent_fill == ABSENT_FILL_ZERO:
        return 0.0
    return dark_background_fill_value(plane)


def draw_pericentrin_dropout_mask(
    batch_size: int,
    probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a per-sample boolean mask, ``True`` where the plane is withheld.

    Parameters
    ----------
    batch_size : int
        Number of samples.
    probability : float
        Withholding rate in [0, 1].
    rng : np.random.Generator
        The loader's worker-local generator; not drawn from when ``probability``
        is 0.

    Returns
    -------
    np.ndarray
        ``(batch_size,)`` bool: ``rng.random(batch_size) < probability``.

    Raises
    ------
    ValueError
        If ``probability`` is outside [0, 1] or ``batch_size`` is negative.

    Notes
    -----
    One independent Bernoulli draw per batch sample. ``rng`` is threaded in
    (never module-global) so the loader's worker-local generator drives it; the
    recorded provenance is the rate, not the per-sample draw sequence.
    """
    value = _validate_probability(probability)
    if batch_size < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}")
    if value == 0.0:
        return np.zeros(batch_size, dtype=bool)
    return rng.random(batch_size) < value


def append_pericentrin_present_channel(
    data: np.ndarray,
    present_mask: np.ndarray,
) -> np.ndarray:
    """Append the binary ``pericentrin_present`` channel (``1.0`` present, ``0.0`` withheld).

    Parameters
    ----------
    data : np.ndarray
        ``(B, C, *spatial)`` batch.
    present_mask : np.ndarray
        ``(B,)`` bool, True where the plane is kept.

    Returns
    -------
    np.ndarray
        A new contiguous float32 ``(B, C + 1, *spatial)`` array.

    Raises
    ------
    ValueError
        If ``data`` has fewer than three axes or the mask does not match the
        batch size.
    """
    arr = np.asarray(data, dtype=np.float32)
    mask = np.asarray(present_mask, dtype=bool)
    if arr.ndim < 3:
        raise ValueError(f"expected batched (B, C, *spatial) array, got shape {arr.shape}")
    if mask.shape != (arr.shape[0],):
        raise ValueError(
            f"present_mask shape {mask.shape} does not match batch size {arr.shape[0]}"
        )
    indicator = np.zeros((arr.shape[0], 1, *arr.shape[2:]), dtype=np.float32)
    if mask.any():
        indicator[mask, 0] = 1.0
    return np.ascontiguousarray(np.concatenate([arr, indicator], axis=1), dtype=np.float32)


def withhold_pericentrin_plane(
    data: np.ndarray,
    *,
    policy: PericentrinMaskingPolicy,
    channel_index: int = PERICENTRIN_CHANNEL_INDEX,
    samples: np.ndarray | None = None,
) -> np.ndarray:
    """Withhold the pericentrin plane of a ``(B, C, *spatial)`` batch under ``policy``.

    A withheld plane of ``data`` is overwritten in place with the policy's fill;
    only the pericentrin channel is ever changed.

    Parameters
    ----------
    data : np.ndarray
        ``(B, C, *spatial)`` batch, modified in place.
    policy : PericentrinMaskingPolicy
        The fill and presence-channel rule.
    channel_index : int, optional
        The pericentrin channel; 2 by default.
    samples : np.ndarray or None, optional
        ``(B,)`` bool selecting the samples to withhold (training); ``None``
        withholds every sample (validation and inference).

    Returns
    -------
    np.ndarray
        Under a policy with a presence channel, a new ``(B, C + 1, *spatial)``
        float32 array with ``pericentrin_present`` appended (``0.0`` withheld,
        ``1.0`` kept); otherwise ``data`` itself.

    Raises
    ------
    ValueError
        If ``data`` has no channel axis or lacks the pericentrin channel, or
        ``samples`` does not match the batch size.
    """
    _require_pericentrin_plane(data, channel_index)
    batch_size = int(data.shape[0])
    if samples is None:
        dropped = np.ones(batch_size, dtype=bool)
    else:
        dropped = np.asarray(samples, dtype=bool)
        if dropped.shape != (batch_size,):
            raise ValueError(
                f"samples mask shape {dropped.shape} does not match batch size {batch_size}"
            )
    for sample_idx in np.flatnonzero(dropped):
        data[sample_idx, channel_index] = absent_plane_fill_value(
            data[sample_idx, channel_index], policy=policy
        )
    if policy.presence_channel:
        return append_pericentrin_present_channel(data, ~dropped)
    return data


def apply_pericentrin_dropout(
    data: np.ndarray,
    *,
    rng: np.random.Generator,
    policy: PericentrinMaskingPolicy,
    channel_index: int = PERICENTRIN_CHANNEL_INDEX,
) -> tuple[np.ndarray, np.ndarray]:
    """Withhold a random subset of the batch's pericentrin planes in place.

    Draws one Bernoulli per batch sample at ``policy.withholding_probability``
    (:func:`draw_pericentrin_dropout_mask`) and withholds the selected samples'
    plane through :func:`withhold_pericentrin_plane`, the same fill the
    validation and inference path writes.

    Parameters
    ----------
    data : np.ndarray
        Batch of shape ``(B, C, *spatial)``.
    rng : np.random.Generator
        Generator for the independent draws.
    policy : PericentrinMaskingPolicy
        Withholding probability, fill and presence-channel rule.
    channel_index : int, optional
        Index of the pericentrin channel.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        The batch as :func:`withhold_pericentrin_plane` returns it, and the
        ``(B,)`` boolean mask identifying the samples withheld.

    Raises
    ------
    ValueError
        If ``data`` lacks the pericentrin channel.
    """
    _require_pericentrin_plane(data, channel_index)
    mask = draw_pericentrin_dropout_mask(data.shape[0], policy.withholding_probability, rng)
    out = withhold_pericentrin_plane(
        data, policy=policy, channel_index=channel_index, samples=mask
    )
    return out, mask


def withhold_pericentrin_from_image(
    image_chw: np.ndarray,
    *,
    policy: PericentrinMaskingPolicy,
    channel_index: int = PERICENTRIN_CHANNEL_INDEX,
) -> np.ndarray:
    """Withhold the pericentrin plane of one ``(C, H, W)`` image under ``policy``; return a copy.

    The inference and whole-image-scoring paths hand one image at a time (channels
    first, no batch axis). The plane is overwritten with the policy's fill. Under a
    policy with a presence channel, a three-channel image gains a zero
    ``pericentrin_present`` plane, and an image that already carries that slot (a
    four-channel network input assembled with an empty slot) has it set to zero.

    Parameters
    ----------
    image_chw : np.ndarray
        One image with channels first.
    policy : PericentrinMaskingPolicy
        Fill and presence-channel rule.
    channel_index : int, optional
        Index of the pericentrin channel.

    Returns
    -------
    np.ndarray
        A float32 copy; the input is not modified.

    Raises
    ------
    ValueError
        If the image is not 3-D or lacks the pericentrin channel.
    """
    arr = np.asarray(image_chw, dtype=np.float32).copy()
    if arr.ndim != 3:
        raise ValueError(
            "withhold_pericentrin_from_image expects a single (C, H, W) image; got "
            f"shape {arr.shape}"
        )
    if channel_index >= arr.shape[0]:
        raise ValueError(
            f"pericentrin plane at channel index {channel_index} is absent from a "
            f"{arr.shape[0]}-channel image"
        )
    arr[channel_index] = absent_plane_fill_value(arr[channel_index], policy=policy)
    if not policy.presence_channel:
        return arr
    indicator_index = channel_index + 1
    if arr.shape[0] > indicator_index:
        arr[indicator_index] = 0.0
        return arr
    zeros = np.zeros((1, arr.shape[1], arr.shape[2]), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, zeros], axis=0), dtype=np.float32)


def pericentrin_masking_provenance(
    policy: PericentrinMaskingPolicy,
    channel_index: int = PERICENTRIN_CHANNEL_INDEX,
) -> Mapping[str, object]:
    """Record the masking mode, withholding rate, fill and channel counts.

    Parameters
    ----------
    policy : PericentrinMaskingPolicy
        Masking policy used for training.
    channel_index : int, optional
        Index of the pericentrin channel in the exported training data.

    Returns
    -------
    Mapping[str, object]
        ``mode``, ``channel_index``, ``dropout_probability``,
        ``inference_channels`` (2) and ``training_channels`` (3); then
        ``absent_plane_value`` (0.0) under the zero fill or
        ``absent_plane_fill`` (``per_image_p1_fallback_-1.0``) under the dark
        fill; ``indicator_channel_index`` and ``network_input_channels`` under a
        presence channel; ``schedule_source`` when the policy has one.
    """
    record: dict[str, object] = {
        "mode": policy.mode,
        "channel_index": int(channel_index),
        "dropout_probability": _validate_probability(policy.withholding_probability),
        "inference_channels": 2,
        "training_channels": _EXPORTED_CHANNELS,
    }
    if policy.absent_fill == ABSENT_FILL_ZERO:
        record["absent_plane_value"] = 0.0
    else:
        record["absent_plane_fill"] = (
            f"per_image_p{int(DARK_BACKGROUND_PERCENTILE)}_fallback_{DEFAULT_DARK_BACKGROUND_FILL}"
        )
    if policy.presence_channel:
        record["indicator_channel_index"] = int(channel_index + 1)
        record["network_input_channels"] = policy.network_input_channels
    if policy.schedule_source is not None:
        record["schedule_source"] = policy.schedule_source
    return record
