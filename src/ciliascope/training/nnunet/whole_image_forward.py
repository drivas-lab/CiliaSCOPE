"""Unified tiled + Gaussian + mirroring-TTA forward for multi-head cilium networks.

This module provides the single tiled sliding-window + Gaussian importance
weighting + mirroring-TTA multi-head forward (:func:`predict_tiled_multihead`,
and :func:`predict_multihead_ensemble` over several checkpoints) shared by:

* inference (:class:`~ciliascope.inference.runners.nnunet_cilium_runner.NnUnetPredictorSession`),
* held-out and selection-set validation scoring (:mod:`ciliascope.training.nnunet.aux_heads_scoring`),
* offline distillation teacher precomputation
  (:mod:`ciliascope.training.nnunet.basal_body_distillation.teacher_logit_precompute`).

Notes
-----
Multi-head cilium networks use ``InstanceNorm2d`` and are trained on patches
(512x512 by default, :data:`DEFAULT_TILE_SIZE`). Running an untiled whole-image
forward introduces train/test InstanceNorm2d distribution shift, requires a
second forward pass beside nnU-Net's sliding-window segmentation predictor, and
spikes GPU VRAM to 7-11 GiB on large fields.

All three callers use nnU-Net's tiling rule and :func:`whole_image_forward_context`
with gradients off. CUDA uses fp16 autocast with cuDNN autotuning disabled.
Each tile takes the dtype of the network's parameters. On Apple's MPS backend the
cilium runner's predictor holds the network in float16
(:func:`multihead_network_dtype`); scoring and teacher precompute leave it in
float32. Each passes the tile size (the plan's patch) and the mirroring axes its
checkpoint resolves to (:mod:`ciliascope.training.nnunet.inference_mirroring`),
so the views are the same ones too.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn.functional as F

#: Default 2D sliding-window tile size matching nnU-Net's 512x512 training patches.
DEFAULT_TILE_SIZE: tuple[int, int] = (512, 512)
#: Default overlap stride fraction matching nnU-Net's 0.5 tile step size.
DEFAULT_TILE_STEP_SIZE: float = 0.5
#: Default 2D mirroring TTA axes (0 = height, 1 = width -> 4 views).
DEFAULT_MIRROR_AXES: tuple[int, ...] = (0, 1)


@contextmanager
def whole_image_forward_context(device: torch.device) -> Iterator[None]:
    """The execution context every multi-head forward of a cilium model runs in.

    Parameters
    ----------
    device : torch.device
        The device the forward runs on; only its ``type`` is read.

    Yields
    ------
    None

    Notes
    -----
    Gradients are off. On CUDA the forward runs under fp16 autocast, the
    precision the network trains and validates under; on any other device no
    autocast is applied. ``torch.backends.cudnn.benchmark`` is set false for the
    context's duration, on every device, and the incoming setting is restored on
    exit so a training process that scores a panel mid-run keeps its own
    configuration.
    """
    prior_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    precision = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if device.type == "cuda"
        else nullcontext()
    )
    try:
        with torch.no_grad(), precision:
            yield
    finally:
        torch.backends.cudnn.benchmark = prior_benchmark


def compute_sliding_window_steps(
    image_size: int,
    tile_size: int,
    step_size: float = DEFAULT_TILE_STEP_SIZE,
) -> tuple[int, ...]:
    """Tile start positions along one axis, computed by nnU-Net's own function.

    Parameters
    ----------
    image_size : int
        Axis length in pixels.
    tile_size : int
        Tile length along the axis in pixels.
    step_size : float
        Tile step as a fraction of the tile, in ``(0, 1]``.

    Returns
    -------
    tuple[int, ...]
        Start positions from nnU-Net's ``compute_steps_for_sliding_window``. An
        axis no longer than the tile has one tile, at 0 (nnU-Net pads such an
        axis up to the tile before placing it).

    Raises
    ------
    ValueError
        If ``image_size`` or ``tile_size`` is not positive, or ``step_size`` is
        outside ``(0, 1]``.
    """
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

    if image_size <= 0 or tile_size <= 0:
        raise ValueError(f"image_size and tile_size must be positive, got {image_size}, {tile_size}")
    if not 0.0 < float(step_size) <= 1.0:
        raise ValueError(f"step_size must be in (0, 1], got {step_size!r}")
    if image_size <= tile_size:
        return (0,)
    (steps,) = compute_steps_for_sliding_window((int(image_size),), (int(tile_size),), float(step_size))
    return tuple(int(step) for step in steps)


def gaussian_importance_map(
    tile_size: tuple[int, int],
    *,
    sigma_scale: float = 1.0 / 8.0,
) -> np.ndarray:
    """nnU-Net's 2D Gaussian importance map for sliding-window blending, peak 1.

    Parameters
    ----------
    tile_size : tuple[int, int]
        ``(rows, columns)`` of the tile, in pixels.
    sigma_scale : float
        Gaussian sigma as a fraction of the tile length on each axis.

    Returns
    -------
    np.ndarray
        float32 ``tile_size`` map with peak 1, a fresh copy (nnU-Net's
        ``compute_gaussian`` caches its tensor).

    Raises
    ------
    ValueError
        If either tile dimension is not positive.

    Notes
    -----
    nnU-Net filters a unit impulse at ``n // 2`` with a Gaussian of sigma
    ``n * sigma_scale`` (truncated at four sigma) and raises the zeros beyond
    the truncation to the smallest positive weight. Its scale cancels in the
    weighted average, so the map is returned with peak 1
    (``value_scaling_factor=1``).
    """
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    th, tw = int(tile_size[0]), int(tile_size[1])
    if th <= 0 or tw <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size!r}")
    kernel = compute_gaussian(
        (th, tw),
        sigma_scale=float(sigma_scale),
        value_scaling_factor=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    # compute_gaussian caches its tensor; hand out a copy.
    return np.array(kernel.numpy(), dtype=np.float32, copy=True)


def _mirror_dim_combinations(mirror_axes: Sequence[int] | None) -> tuple[tuple[int, ...], ...]:
    """Subsets of spatial dims (in 4D NCHW coordinates) to flip for mirroring TTA."""
    if not mirror_axes:
        return ((),)
    normalized: list[int] = []
    for axis in mirror_axes:
        a = int(axis)
        if a not in (0, 1):
            raise ValueError(f"2D mirror_axes entries must be 0 or 1, got {mirror_axes!r}")
        if a not in normalized:
            normalized.append(a)
    # Map 2D spatial axis (0=H, 1=W) to NCHW tensor dims (-2, -1).
    dims = [a - 2 for a in normalized]
    combos: list[tuple[int, ...]] = []
    for r in range(len(dims) + 1):
        for subset in itertools.combinations(dims, r):
            combos.append(tuple(subset))
    return tuple(combos)


def multihead_network_dtype(device: torch.device | str | None) -> torch.dtype:
    """The dtype a multi-head cilium network is held in to predict on ``device``.

    Parameters
    ----------
    device : torch.device | str | None
        The prediction device; ``None`` is treated as not MPS.

    Returns
    -------
    torch.dtype
        ``torch.float16`` on MPS, ``torch.float32`` elsewhere (CUDA computes in
        float16 through the autocast of :func:`whole_image_forward_context`).

    Notes
    -----
    MPS autocast keeps every ``InstanceNorm2d`` in float32 and pays two casts
    around each, which made it about 10% slower than float32 on an Apple M3
    Pro; holding the whole network in float16 instead took about 24% off the
    cilium pass and 1 GiB off its peak memory. On 14 fields spanning every cohort and both microscopes of the
    lab corpus, uint8 and uint16, the brightest, the dimmest and the largest
    normalized intensities (where float16 normalization statistics would
    overflow first), plus two held-out fields, the 3-seed ResEnc-M ensemble's
    float16 masks differed from float32 at 5 of 63,421 foreground pixels under
    both PyTorch 2.5.1 and 2.11, matched all 341 cilia (smallest IoU 0.985),
    moved no base point, and produced no non-finite value.
    """
    if device is not None and torch.device(device).type == "mps":
        return torch.float16
    return torch.float32


def _network_input_dtype(model) -> torch.dtype:
    """The floating dtype of a network's parameters, which its input tiles take."""
    if isinstance(model, torch.nn.Module):
        for parameter in model.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
    return torch.float32


def _resolve_model_device(model, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _ensure_model_on_device(model, run_device: torch.device) -> None:
    """Move a torch.nn.Module onto ``run_device`` when parameters/buffers sit elsewhere.

    ``nnUNetPredictor.initialize_from_trained_model_folder`` instantiates its
    network on CPU and only moves it inside nnU-Net's own prediction entry
    point. Moving the module here guarantees ``predict_tiled_multihead`` and
    ``predict_multihead_ensemble`` match the input tile device on CUDA and MPS.
    """
    if not isinstance(model, torch.nn.Module):
        return
    needs_move = any(p.device != run_device for p in model.parameters()) or any(
        b.device != run_device for b in model.buffers()
    )
    if needs_move:
        model.to(run_device)


def _finest_seg_tensor(seg_output) -> torch.Tensor:
    if isinstance(seg_output, (list, tuple)):
        return seg_output[0]
    return seg_output


def should_batch_mirror_views(device: torch.device | str) -> bool:
    """Whether mirroring-TTA views for one tile are batched into one forward on ``device``.

    Parameters
    ----------
    device : torch.device | str
        The prediction device.

    Returns
    -------
    bool
        True on CUDA and MPS, which evaluate the views together; false
        elsewhere (CPU), which evaluates one view at a time.
    """
    return torch.device(device).type in {"cuda", "mps"}


class ResidentEnsembleWeights:
    """Ensemble member weights kept on the inference device for fast swapping.

    Built with :meth:`from_state_dicts`; :meth:`apply` copies one member into
    the bound network in place.

    Attributes
    ----------
    device : torch.device
        The device the member tensors and the network sit on.

    Notes
    -----
    ResEnc-M networks alias convolution and normalization tensors under multiple
    attribute paths in ``state_dict`` (382 unique tensors under 1,370 keys).
    Holding one deduplicated bank per ensemble member on ``device`` in the
    checkpoint's storage dtype (e.g. float16) and copying each unique tensor
    directly into the resident network eliminates repeated host-to-device
    transfers and redundant aliased copies while staying bit-identical to
    ``model.load_state_dict``.

    Each swap looks the network's tensors up again by key, so it still writes
    into the live parameters and buffers after ``Module.to`` has replaced the
    buffer tensors.
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        device: torch.device,
        member_pairs: tuple[tuple[tuple[str, torch.Tensor], ...], ...],
        member_state_dicts: tuple[dict[str, torch.Tensor], ...],
        active_index: int | None = None,
    ) -> None:
        self.device = device
        self._model = model
        self._member_pairs = member_pairs
        self._member_state_dicts = member_state_dicts
        self._active_index = active_index

    @classmethod
    def from_state_dicts(
        cls,
        model: torch.nn.Module,
        state_dicts: Sequence[Mapping[str, torch.Tensor]],
        *,
        device: torch.device | str | None = None,
        active_index: int | None = None,
    ) -> ResidentEnsembleWeights:
        """Bank each member's unique tensors on the network's device.

        Moves ``model`` onto the resolved device when any of its parameters or
        buffers sit elsewhere.

        Parameters
        ----------
        model : torch.nn.Module
            The network the members are copied into.
        state_dicts : Sequence[Mapping[str, torch.Tensor]]
            One state dict per ensemble member, each with exactly the
            network's keys.
        device : torch.device | str | None
            Target device; ``None`` takes the device of the network's first
            parameter, or CPU when it has none.
        active_index : int | None
            The member already loaded into ``model``, or ``None``.

        Returns
        -------
        ResidentEnsembleWeights

        Raises
        ------
        ValueError
            If ``state_dicts`` is empty.
        RuntimeError
            If a member's keys differ from the network's, or a member tensor's
            shape differs from the network tensor it fills.

        Notes
        -----
        Aliased keys are collapsed by the identity of the live tensor (data
        pointer, shape, stride, dtype); keeping the last key for each unique
        tensor reproduces ``load_state_dict``'s overwrite order. Member tensors
        keep their stored dtype and are only moved to the device.
        """
        if not state_dicts:
            raise ValueError("ResidentEnsembleWeights requires at least one state_dict")
        run_device = _resolve_model_device(model, device)
        _ensure_model_on_device(model, run_device)

        # The live state_dict (keep_vars=True) exposes the tensors themselves, so
        # aliased keys collapse to one unique target.
        live_state = model.state_dict(keep_vars=True)
        model_keys = tuple(live_state.keys())
        model_key_set = set(model_keys)

        unique_id_to_target: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor] = {}
        unique_id_to_key: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], str] = {}
        key_to_unique_id: dict[str, tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype]] = {}
        for key, target in live_state.items():
            uid = (int(target.data_ptr()), tuple(target.shape), tuple(target.stride()), target.dtype)
            unique_id_to_target[uid] = target
            unique_id_to_key[uid] = key
            key_to_unique_id[key] = uid
        unique_entries = tuple(
            (uid, unique_id_to_target[uid], unique_id_to_key[uid]) for uid in unique_id_to_target
        )

        member_pairs_list: list[tuple[tuple[str, torch.Tensor], ...]] = []
        member_state_dicts_list: list[dict[str, torch.Tensor]] = []
        for member_idx, state_dict in enumerate(state_dicts):
            incoming_keys = set(state_dict.keys())
            missing = sorted(model_key_set - incoming_keys)
            unexpected = sorted(incoming_keys - model_key_set)
            if missing or unexpected:
                raise RuntimeError(
                    f"ensemble member {member_idx} state_dict mismatch: "
                    f"missing={missing[:5]}, unexpected={unexpected[:5]}"
                )
            pairs: list[tuple[str, torch.Tensor]] = []
            resident_by_uid: dict[
                tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor
            ] = {}
            for uid, target, canonical_key in unique_entries:
                source = state_dict[canonical_key]
                if tuple(source.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"ensemble member {member_idx} shape mismatch for {canonical_key!r}: "
                        f"checkpoint has {tuple(source.shape)}, model expects {tuple(target.shape)}"
                    )
                resident = source.detach().to(device=run_device)
                pairs.append((canonical_key, resident))
                resident_by_uid[uid] = resident
            member_pairs_list.append(tuple(pairs))
            # Expose full-key dicts sharing the same deduplicated device tensors
            # so callers that still read predictor.list_of_parameters can drop
            # the original CPU state_dicts without duplicating weight memory.
            member_state_dicts_list.append(
                {key: resident_by_uid[key_to_unique_id[key]] for key in model_keys}
            )

        return cls(
            model=model,
            device=run_device,
            member_pairs=tuple(member_pairs_list),
            member_state_dicts=tuple(member_state_dicts_list),
            active_index=active_index,
        )

    def __len__(self) -> int:
        return len(self._member_pairs)

    @property
    def unique_tensor_count(self) -> int:
        """Number of unique tensors per member; 0 with no members."""
        return len(self._member_pairs[0]) if self._member_pairs else 0

    def state_dicts(self) -> tuple[dict[str, torch.Tensor], ...]:
        """Full-key state dicts backed by the deduplicated on-device tensors."""
        return self._member_state_dicts

    def invalidate(self) -> None:
        """Forget which member is currently loaded into the network."""
        self._active_index = None

    def apply(self, member_index: int) -> None:
        """Copy member ``member_index`` into the bound network in place.

        Overwrites the network's parameters and buffers under ``torch.no_grad``;
        nothing is copied when that member is recorded as already loaded.

        Parameters
        ----------
        member_index : int
            Index of the member, in the order the state dicts were given.

        Raises
        ------
        IndexError
            If ``member_index`` is out of range.
        """
        if self._active_index == member_index:
            return
        live_state = self._model.state_dict(keep_vars=True)
        with torch.no_grad():
            for key, source in self._member_pairs[member_index]:
                live_state[key].copy_(source)
        self._active_index = member_index


def predict_tiled_multihead(
    model,
    image_chw: np.ndarray,
    *,
    tile_size: tuple[int, int] = DEFAULT_TILE_SIZE,
    step_size: float = DEFAULT_TILE_STEP_SIZE,
    use_gaussian: bool = True,
    mirror_axes: Sequence[int] | None = DEFAULT_MIRROR_AXES,
    device: torch.device | str | None = None,
    batch_mirror_views: bool | None = None,
) -> dict[str, np.ndarray]:
    """Predict segmentation and base-head logits in one tiled + Gaussian + TTA pass.

    Moves ``model`` onto the run device when its parameters or buffers sit
    elsewhere.

    Parameters
    ----------
    model
        The multi-head network; called on an ``(N, C, h, w)`` tile batch, it
        returns a mapping with ``seg`` (a tensor, or a list or tuple whose
        first entry is the full-resolution tensor) and ``base_heatmap``.
    image_chw : np.ndarray
        Preprocessed ``(C, Y, X)`` array on the model grid; cast to float32.
    tile_size : tuple[int, int]
        ``(rows, columns)`` tile size in pixels; each must be a multiple of the
        network's ``downsampling_factor`` (1 when absent).
    step_size : float
        Tile step as a fraction of the tile, in ``(0, 1]``.
    use_gaussian : bool
        Weight tiles by :func:`gaussian_importance_map`; uniform weights when
        false.
    mirror_axes : Sequence[int] | None
        Spatial axes to mirror over, each 0 (rows) or 1 (columns); empty or
        ``None`` for the plain view only.
    device : torch.device | str | None
        Run device; ``None`` takes the device of the network's first
        parameter, or CPU.
    batch_mirror_views : bool | None
        Forward a tile's mirror views as one batch; ``None`` decides by
        :func:`should_batch_mirror_views`. Views are batched only for a
        ``torch.nn.Module`` and more than one view.

    Returns
    -------
    dict[str, np.ndarray]
        float32 arrays on the input grid:

        - ``seg_logits``: ``(num_seg_classes, Y, X)``
        - ``seg_probs``: ``(num_seg_classes, Y, X)`` (softmax of ``seg_logits``
          over the class axis)
        - ``base_logits``: ``(1, Y, X)``
        - ``base_pred``: ``(Y, X)`` (view of ``base_logits[0]``)

    Raises
    ------
    ValueError
        If ``image_chw`` is not 3-D, a tile dimension is not positive or not a
        multiple of the downsampling factor, a mirror axis is not 0 or 1, or
        ``step_size`` is outside ``(0, 1]``.

    Notes
    -----
    Tiles are placed as nnU-Net's predictor places them: an axis shorter than
    the tile is zero-padded up to it, half before (rounded down) and the rest
    after, as acvl_utils ``pad_nd_image`` pads, longer axes are left unpadded,
    and tile starts come from nnU-Net's step function
    (:func:`compute_sliding_window_steps`).

    Each tile is forwarded with ``deep_supervision=False`` and the network in
    eval mode (both restored afterwards), under
    :func:`whole_image_forward_context`, in the dtype of the network's
    parameters, once per mirror view: every subset of ``mirror_axes``,
    including the empty one, so two axes give four views. Each view's outputs
    are flipped back and the views are averaged with equal weight 1/n_views.
    The averaged tile logits, multiplied by the tile weight map, are summed
    into float32 accumulators, as are the weights; the image logits are the
    accumulated sums divided by the accumulated weight (clamped below at
    1e-8), cropped back to ``(Y, X)``. Segmentation and base logits are
    combined identically.

    For a float32 network the segmentation logits then equal nnU-Net's
    sliding-window logits up to the float16 rounding of nnU-Net's
    accumulators; a network held in float16 (the cilium runner's choice on
    MPS, where nnU-Net's own predictor computes in float32) gives masks that
    can differ from nnU-Net's at a few pixels.
    """
    image = np.ascontiguousarray(image_chw, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"predict_tiled_multihead expects (C, H, W), got shape {image.shape}")
    orig_h, orig_w = int(image.shape[-2]), int(image.shape[-1])
    run_device = _resolve_model_device(model, device)
    _ensure_model_on_device(model, run_device)
    input_dtype = _network_input_dtype(model)

    req_th, req_tw = int(tile_size[0]), int(tile_size[1])
    if req_th <= 0 or req_tw <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size!r}")
    factor = int(getattr(model, "downsampling_factor", 1) or 1)
    if req_th % factor or req_tw % factor:
        raise ValueError(
            f"tile_size {tile_size!r} is not a multiple of the network's downsampling "
            f"factor {factor}"
        )

    # Zero-pad a short axis up to the tile as nnU-Net does (see Notes).
    eff_th, eff_tw = req_th, req_tw
    padded_h = max(orig_h, eff_th)
    padded_w = max(orig_w, eff_tw)
    top = (padded_h - orig_h) // 2
    left = (padded_w - orig_w) // 2
    image_tensor = torch.from_numpy(image).unsqueeze(0)  # (1, C, H, W) on CPU
    if padded_h != orig_h or padded_w != orig_w:
        image_tensor = F.pad(
            image_tensor,
            (left, padded_w - orig_w - left, top, padded_h - orig_h - top),
        )

    row_steps = compute_sliding_window_steps(padded_h, eff_th, step_size=step_size)
    col_steps = compute_sliding_window_steps(padded_w, eff_tw, step_size=step_size)
    mirror_combos = _mirror_dim_combinations(mirror_axes)
    inv_views = 1.0 / float(len(mirror_combos))

    if use_gaussian:
        weight_np = gaussian_importance_map((eff_th, eff_tw))
    else:
        weight_np = np.ones((eff_th, eff_tw), dtype=np.float32)

    weight_t = torch.from_numpy(weight_np).to(run_device)
    seg_accum_t: torch.Tensor | None = None
    base_accum_t = torch.zeros((1, padded_h, padded_w), dtype=torch.float32, device=run_device)
    weight_accum_t = torch.zeros((padded_h, padded_w), dtype=torch.float32, device=run_device)

    prior_deep_supervision = bool(getattr(model, "deep_supervision", False))
    has_ds_attr = hasattr(model, "deep_supervision")
    if has_ds_attr:
        model.deep_supervision = False
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    use_batched_mirrors = (
        should_batch_mirror_views(run_device)
        if batch_mirror_views is None
        else bool(batch_mirror_views)
    )
    batch_views = (
        use_batched_mirrors
        and len(mirror_combos) > 1
        and isinstance(model, torch.nn.Module)
    )
    try:
        with whole_image_forward_context(run_device):
            for r0 in row_steps:
                r1 = r0 + eff_th
                for c0 in col_steps:
                    c1 = c0 + eff_tw
                    # A blocking copy: on MPS (PyTorch 2.11) a non-blocking copy of
                    # a strided slice of pageable host memory can deliver corrupted
                    # pixels once several are queued, and from pageable memory it
                    # overlaps nothing on CUDA either.
                    tile = image_tensor[:, :, r0:r1, c0:c1].to(run_device).to(input_dtype)
                    if batch_views:
                        views = [
                            torch.flip(tile, dims=flip_dims) if flip_dims else tile
                            for flip_dims in mirror_combos
                        ]
                        out = model(torch.cat(views, dim=0))
                        seg_views = _finest_seg_tensor(out["seg"]).float()
                        base_views = out["base_heatmap"].float()
                        seg_tile_sum: torch.Tensor | None = None
                        base_tile_sum: torch.Tensor | None = None
                        for idx, flip_dims in enumerate(mirror_combos):
                            sv = seg_views[idx : idx + 1]
                            bv = base_views[idx : idx + 1]
                            if flip_dims:
                                sv = torch.flip(sv, dims=flip_dims)
                                bv = torch.flip(bv, dims=flip_dims)
                            if seg_tile_sum is None:
                                seg_tile_sum = sv
                                base_tile_sum = bv
                            else:
                                seg_tile_sum = seg_tile_sum + sv
                                base_tile_sum = base_tile_sum + bv
                    else:
                        seg_tile_sum = None
                        base_tile_sum = None
                        for flip_dims in mirror_combos:
                            x_view = torch.flip(tile, dims=flip_dims) if flip_dims else tile
                            out = model(x_view)
                            seg_view = _finest_seg_tensor(out["seg"]).float()
                            base_view = out["base_heatmap"].float()
                            if flip_dims:
                                seg_view = torch.flip(seg_view, dims=flip_dims)
                                base_view = torch.flip(base_view, dims=flip_dims)
                            if seg_tile_sum is None:
                                seg_tile_sum = seg_view
                                base_tile_sum = base_view
                            else:
                                seg_tile_sum = seg_tile_sum + seg_view
                                base_tile_sum = base_tile_sum + base_view
                    assert seg_tile_sum is not None and base_tile_sum is not None
                    seg_tile = (seg_tile_sum * inv_views)[0]
                    base_tile = (base_tile_sum * inv_views)[0]
                    if seg_accum_t is None:
                        seg_accum_t = torch.zeros(
                            (int(seg_tile.shape[0]), padded_h, padded_w),
                            dtype=torch.float32,
                            device=run_device,
                        )
                    seg_accum_t[:, r0:r1, c0:c1] += seg_tile * weight_t.unsqueeze(0)
                    base_accum_t[:, r0:r1, c0:c1] += base_tile * weight_t.unsqueeze(0)
                    weight_accum_t[r0:r1, c0:c1] += weight_t
    finally:
        if has_ds_attr:
            model.deep_supervision = prior_deep_supervision
        if was_training and hasattr(model, "train"):
            model.train()

    assert seg_accum_t is not None
    inv_weight_t = 1.0 / torch.clamp(weight_accum_t, min=1e-8)
    rows = slice(top, top + orig_h)
    cols = slice(left, left + orig_w)
    seg_logits_t = (seg_accum_t * inv_weight_t.unsqueeze(0))[:, rows, cols]
    base_logits_t = (base_accum_t * inv_weight_t.unsqueeze(0))[:, rows, cols]
    seg_probs_t = F.softmax(seg_logits_t.unsqueeze(0), dim=1)[0]
    seg_logits = np.ascontiguousarray(seg_logits_t.cpu().numpy(), dtype=np.float32)
    base_logits = np.ascontiguousarray(base_logits_t.cpu().numpy(), dtype=np.float32)
    seg_probs = np.ascontiguousarray(seg_probs_t.cpu().numpy(), dtype=np.float32)
    return {
        "seg_logits": seg_logits,
        "seg_probs": seg_probs,
        "base_logits": base_logits,
        "base_pred": np.ascontiguousarray(base_logits[0], dtype=np.float32),
    }


def predict_multihead_ensemble(
    model,
    image_chw: np.ndarray,
    *,
    state_dicts: Sequence[dict] | None = None,
    resident_weights: ResidentEnsembleWeights | None = None,
    tile_size: tuple[int, int] = DEFAULT_TILE_SIZE,
    step_size: float = DEFAULT_TILE_STEP_SIZE,
    use_gaussian: bool = True,
    mirror_axes: Sequence[int] | None = DEFAULT_MIRROR_AXES,
    device: torch.device | str | None = None,
    batch_mirror_views: bool | None = None,
) -> dict[str, np.ndarray]:
    """Run :func:`predict_tiled_multihead` across one or more checkpoints and ensemble.

    Loading a member overwrites ``model``'s weights in place, and the last
    member loaded stays in it.

    Parameters
    ----------
    model
        The multi-head network the members are loaded into.
    image_chw : np.ndarray
        Preprocessed ``(C, Y, X)`` array on the model grid.
    state_dicts : Sequence[dict] | None
        Member weights, loaded with ``model.load_state_dict``; used only when
        ``resident_weights`` is ``None``. ``None`` or empty runs ``model`` as
        it stands.
    resident_weights : ResidentEnsembleWeights | None
        Members whose deduplicated on-device tensors are copied into ``model``
        without calling ``load_state_dict``.
    tile_size, step_size, use_gaussian, mirror_axes, device, batch_mirror_views
        As for :func:`predict_tiled_multihead`.

    Returns
    -------
    dict[str, np.ndarray]
        The keys of :func:`predict_tiled_multihead`. With one member (or none)
        its output unchanged; otherwise the ensemble's ``seg_logits``,
        ``seg_probs``, ``base_logits`` ``(1, Y, X)`` and ``base_pred``
        ``(Y, X)``.

    Raises
    ------
    ValueError
        As :func:`predict_tiled_multihead` raises.

    Notes
    -----
    Segmentation logits are averaged across members (in float64, then cast to
    float32) and ``seg_probs`` is their softmax over the class axis.
    This follows nnU-Net's rule of averaging logits before softmax.
    Averaging probabilities can change the winning class. Base-head logit
    planes are combined shift-invariantly via
    :func:`~ciliascope.inference.postprocess.base_endpoint_side.ensemble_base_logit_planes`
    so arbitrary per-checkpoint additive logit offsets cannot affect base calls.
    """
    from ciliascope.inference.postprocess.base_endpoint_side import ensemble_base_logit_planes

    run_device = _resolve_model_device(model, device)
    _ensure_model_on_device(model, run_device)

    if resident_weights is not None:
        member_count = len(resident_weights)
        if member_count == 1:
            resident_weights.apply(0)
            return predict_tiled_multihead(
                model,
                image_chw,
                tile_size=tile_size,
                step_size=step_size,
                use_gaussian=use_gaussian,
                mirror_axes=mirror_axes,
                device=device,
                batch_mirror_views=batch_mirror_views,
            )
        seg_logits_members: list[np.ndarray] = []
        base_planes: list[np.ndarray] = []
        for idx in range(member_count):
            resident_weights.apply(idx)
            out = predict_tiled_multihead(
                model,
                image_chw,
                tile_size=tile_size,
                step_size=step_size,
                use_gaussian=use_gaussian,
                mirror_axes=mirror_axes,
                device=device,
                batch_mirror_views=batch_mirror_views,
            )
            seg_logits_members.append(out["seg_logits"].astype(np.float64, copy=False))
            base_planes.append(out["base_pred"])
    elif state_dicts is None or len(state_dicts) == 0:
        return predict_tiled_multihead(
            model,
            image_chw,
            tile_size=tile_size,
            step_size=step_size,
            use_gaussian=use_gaussian,
            mirror_axes=mirror_axes,
            device=device,
            batch_mirror_views=batch_mirror_views,
        )
    elif len(state_dicts) == 1:
        model.load_state_dict(state_dicts[0])
        return predict_tiled_multihead(
            model,
            image_chw,
            tile_size=tile_size,
            step_size=step_size,
            use_gaussian=use_gaussian,
            mirror_axes=mirror_axes,
            device=device,
            batch_mirror_views=batch_mirror_views,
        )
    else:
        seg_logits_members = []
        base_planes = []
        for params in state_dicts:
            model.load_state_dict(params)
            out = predict_tiled_multihead(
                model,
                image_chw,
                tile_size=tile_size,
                step_size=step_size,
                use_gaussian=use_gaussian,
                mirror_axes=mirror_axes,
                device=device,
                batch_mirror_views=batch_mirror_views,
            )
            seg_logits_members.append(out["seg_logits"].astype(np.float64, copy=False))
            base_planes.append(out["base_pred"])

    ensemble_seg_logits = np.mean(seg_logits_members, axis=0).astype(np.float32)
    mean_probs = F.softmax(torch.from_numpy(ensemble_seg_logits), dim=0).numpy()
    ensemble_base_pred = ensemble_base_logit_planes(base_planes)
    return {
        "seg_logits": np.ascontiguousarray(ensemble_seg_logits, dtype=np.float32),
        "seg_probs": np.ascontiguousarray(mean_probs, dtype=np.float32),
        "base_logits": np.ascontiguousarray(ensemble_base_pred[None, :, :], dtype=np.float32),
        "base_pred": ensemble_base_pred,
    }


__all__ = [
    "DEFAULT_MIRROR_AXES",
    "DEFAULT_TILE_SIZE",
    "DEFAULT_TILE_STEP_SIZE",
    "ResidentEnsembleWeights",
    "compute_sliding_window_steps",
    "gaussian_importance_map",
    "multihead_network_dtype",
    "predict_multihead_ensemble",
    "predict_tiled_multihead",
    "should_batch_mirror_views",
    "whole_image_forward_context",
]
