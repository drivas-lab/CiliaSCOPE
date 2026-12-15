"""Compound auxiliary-head objective for the nnU-Net multi-head cilium model.

The multi-head model trains segmentation alongside two dense heads. The
segmentation term is nnU-Net's own deep-supervised Dice+CE, computed by the
trainer; this module computes the auxiliary-head losses and the task weights,
so the numerical objective lives in the headless core and the nnU-Net trainer
only forwards the segmentation loss in. The total is
``L = w_seg * L_seg + w_base * L_base + w_nd * L_nd``
(:class:`ciliascope.training.objectives.multitask_loss.FixedWeightedMultiTaskLoss`).

* base endpoint, ``L_base``: a two-way cross-entropy over the two mask-derived
  centreline endpoints of each supervised cilium, a side classifier rather
  than a coordinate regression (:func:`endpoint_side_base_loss`);
* nucleus distance, ``L_nd``: masked smooth-L1
  (:func:`ciliascope.training.objectives.multitask_loss.masked_smooth_l1`) on
  the signed-distance regression over every sample that has a nucleus.

Each head's loss is empty-mask-safe: a batch with no base evidence or no
nucleus contributes exactly ``0`` for that head rather than a NaN.

Head selection (``CILIASCOPE_AUX_HEADS``): ``base`` trains segmentation plus
the base head, ``base_nucleus_distance`` trains segmentation plus the base and
nucleus-distance heads. The network always emits every plane; selection zeroes
a deselected head's weight so it neither drives gradients nor needs scoring.
The reference weights (seg 1.0, base 0.1, nucleus distance 0.001) keep
segmentation dominant while preserving nonzero gradients through each active
auxiliary head; they were not tuned for this model.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from ciliascope.contracts.auxiliary_head_selection import SELECTION_SUPERVISED_HEADS
from ciliascope.inference.postprocess.base_endpoint_side import DEFAULT_ENDPOINT_POOL_RADIUS
from ciliascope.training.objectives.multitask_loss import masked_smooth_l1

#: The task keys the compound objective weights, in a fixed order.
TASK_NAMES: tuple[str, ...] = ("seg", "base", "nucleus_distance")

#: The auxiliary keys this module computes (segmentation is the trainer's).
AUX_TASK_NAMES: tuple[str, ...] = ("base", "nucleus_distance")

#: Default base-head loss weight. ``LEGACY_BASE_LOSS_WEIGHT`` (0.01) is the
#: alternative base weight selectable through ``base_weight`` for ablations.
DEFAULT_BASE_LOSS_WEIGHT: float = 0.1
LEGACY_BASE_LOSS_WEIGHT: float = 0.01

#: Reference fixed weights: segmentation dominant, auxiliary weights that keep
#: each active head's gradient well-conditioned.
REFERENCE_TASK_WEIGHTS: Mapping[str, float] = {
    "seg": 1.0,
    "base": DEFAULT_BASE_LOSS_WEIGHT,
    "nucleus_distance": 0.001,
}

#: Which auxiliary heads each selection trains. Segmentation is always active.
_SELECTION_ACTIVE_HEADS: Mapping[str, frozenset[str]] = SELECTION_SUPERVISED_HEADS

#: The values ``CILIASCOPE_AUX_HEADS`` may take, in a fixed order.
AUX_HEAD_SELECTIONS: tuple[str, ...] = tuple(_SELECTION_ACTIVE_HEADS)


def aux_head_weights_for_selection(
    selection: str,
    *,
    base_weight: float | None = None,
) -> dict[str, float]:
    """Return the task weight map for a head selection.

    Parameters
    ----------
    selection : str
        One of :data:`AUX_HEAD_SELECTIONS` (``"base"``,
        ``"base_nucleus_distance"``).
    base_weight : float | None
        Base-head weight used in place of the reference weight when the base
        head is active (for example ``0.01`` for an ablation); ``None`` keeps
        :data:`DEFAULT_BASE_LOSS_WEIGHT`.

    Returns
    -------
    dict[str, float]
        ``{"seg", "base", "nucleus_distance"}`` weights. Segmentation always
        carries its reference weight; each auxiliary head carries its
        reference weight (or ``base_weight``) when the selection activates it
        and ``0.0`` otherwise, so a deselected head contributes no gradient
        while the network still emits it.

    Raises
    ------
    ValueError
        If ``selection`` is unknown or ``base_weight`` is negative.
    """
    if selection not in _SELECTION_ACTIVE_HEADS:
        raise ValueError(
            f"unknown auxiliary-head selection {selection!r}; "
            f"expected one of {list(AUX_HEAD_SELECTIONS)}"
        )
    if base_weight is not None and float(base_weight) < 0.0:
        raise ValueError(f"base_weight must be non-negative, got {base_weight!r}")
    active = _SELECTION_ACTIVE_HEADS[selection]
    weights = {"seg": float(REFERENCE_TASK_WEIGHTS["seg"])}
    for name in AUX_TASK_NAMES:
        if name not in active:
            weights[name] = 0.0
        elif name == "base" and base_weight is not None:
            weights[name] = float(base_weight)
        else:
            weights[name] = float(REFERENCE_TASK_WEIGHTS[name])
    return weights


def expand_sample_mask(sample_valid: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Broadcast each sample's validity flag across its spatial grid.

    Parameters
    ----------
    sample_valid : torch.Tensor
        Boolean flag per batch item, shape ``(B,)``.
    height : int
        Number of rows.
    width : int
        Number of columns.

    Returns
    -------
    torch.Tensor
        Expanded view of shape ``(B, height, width)``.
    """
    return sample_valid.view(-1, 1, 1).expand(-1, height, width)


def pool_endpoint_logits_torch(
    base_logits: torch.Tensor,
    cilium_instances: torch.Tensor,
    batch_idx: torch.Tensor,
    cilium_ids: torch.Tensor,
    endpoint_coords: torch.Tensor,
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> torch.Tensor:
    """Vectorized masked local mean of ``base_logits`` around each cilium's two endpoints.

    Computes the same disjoint masked ``(2 * pool_radius + 1)`` local mean as
    :func:`ciliascope.inference.postprocess.base_endpoint_side.pooled_endpoint_score`,
    in the dtype of ``base_logits`` (the NumPy function averages in float64),
    entirely on the tensor device with no host synchronization.

    Parameters
    ----------
    base_logits : torch.Tensor
        Shape ``(B, 1, H, W)``.
    cilium_instances : torch.Tensor
        Integer instance labels, shape ``(B, H, W)``.
    batch_idx : torch.Tensor
        Long, shape ``(N,)``: each cilium's batch item.
    cilium_ids : torch.Tensor
        Integer, shape ``(N,)``: each cilium's instance id.
    endpoint_coords : torch.Tensor
        Long, shape ``(N, 2, 2)``: ``(row, col)`` of the two candidate
        endpoints of each cilium.
    pool_radius : int
        Neighbourhood half-width in pixels (default
        ``DEFAULT_ENDPOINT_POOL_RADIUS``, 1, a 3x3 window). ``0`` reads only
        the endpoint pixel.

    Returns
    -------
    torch.Tensor
        Shape ``(N, 2)``: the pooled base-head score at each endpoint; an
        empty ``(0, 2)`` tensor when ``N == 0``.

    Raises
    ------
    ValueError
        If ``pool_radius`` is negative.

    Notes
    -----
    For endpoint ``e`` with partner ``o``, the window pixels ``p`` averaged
    are those inside the image, carrying the cilium's id, and strictly closer
    to ``e`` than to ``o`` in squared pixel distance
    (``|p - e|^2 < |p - o|^2``), so the two neighbourhoods are disjoint even
    on short cilia. The endpoint pixel itself is always included, so the
    support is never empty (the divisor is clamped at 1 as well).
    """
    radius = int(pool_radius)
    if radius < 0:
        raise ValueError(f"pool_radius must be non-negative, got {pool_radius!r}")
    n_cilia = int(batch_idx.shape[0])
    if n_cilia == 0:
        return base_logits.new_empty((0, 2))

    device = base_logits.device
    b_idx = batch_idx.to(device=device, dtype=torch.long)
    c_ids = cilium_ids.to(device=device, dtype=cilium_instances.dtype)
    coords = endpoint_coords.to(device=device, dtype=torch.long)

    if radius == 0:
        b_pair = b_idx[:, None].expand(-1, 2)
        return base_logits[b_pair, 0, coords[:, :, 0], coords[:, :, 1]]

    height, width = int(base_logits.shape[-2]), int(base_logits.shape[-1])
    grid = torch.arange(-radius, radius + 1, device=device, dtype=torch.long)
    off_r, off_c = torch.meshgrid(grid, grid, indexing="ij")
    off_r = off_r.reshape(-1)
    off_c = off_c.reshape(-1)
    n_offsets = int(off_r.numel())
    center_offset = n_offsets // 2

    r_self = coords[:, :, 0]  # (N, 2)
    c_self = coords[:, :, 1]  # (N, 2)
    r_other = coords[:, [1, 0], 0]  # (N, 2)
    c_other = coords[:, [1, 0], 1]  # (N, 2)

    nr = r_self[:, :, None] + off_r[None, None, :]  # (N, 2, K)
    nc = c_self[:, :, None] + off_c[None, None, :]  # (N, 2, K)
    in_bounds = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
    nr_clamped = nr.clamp(0, height - 1)
    nc_clamped = nc.clamp(0, width - 1)

    d_self = (nr - r_self[:, :, None]) ** 2 + (nc - c_self[:, :, None]) ** 2
    d_other = (nr - r_other[:, :, None]) ** 2 + (nc - c_other[:, :, None]) ** 2

    b_exp = b_idx[:, None, None].expand(-1, 2, n_offsets)
    same_cilium = cilium_instances[b_exp, nr_clamped, nc_clamped] == c_ids[:, None, None]
    mask = in_bounds & same_cilium & (d_self < d_other)
    mask[:, :, center_offset] = True

    vals = base_logits[b_exp, 0, nr_clamped, nc_clamped]
    mask_f = mask.to(dtype=vals.dtype)
    return (vals * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp_min(1.0)


def extract_endpoint_pairs_from_masks(
    cilium_instances: torch.Tensor,
    endpoint_candidates: torch.Tensor,
    endpoint_target: torch.Tensor,
    endpoint_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate dense endpoint masks and extract vectorized ``(batch_idx, cilium_ids, coords, labels)``.

    Parameters
    ----------
    cilium_instances : torch.Tensor
        Integer instance labels, ``(B, H, W)``.
    endpoint_candidates, endpoint_target, endpoint_valid : torch.Tensor
        Dense ``(B, H, W)`` masks from
        :func:`ciliascope.training.objectives.base_orientation_target.build_endpoint_side_target`,
        read as booleans.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``batch_idx`` (long, ``(N,)``), ``cilium_ids`` (int32, ``(N,)``),
        ``coords`` (long, ``(N, 2, 2)``, the two candidates of each cilium as
        ``(row, col)`` in row-major order) and ``labels`` (long, ``(N,)``,
        the index 0 or 1 of the base-side candidate), on the device of
        ``cilium_instances``. A cilium with no valid candidate is skipped.

    Raises
    ------
    ValueError
        If the candidate and valid masks differ in support, a target pixel
        lies outside that support, a candidate lies on background
        (``cilium_instances == 0``), a supervised cilium has other than two
        candidates, or other than one of them is marked as the base.
    """
    candidate_mask_all = endpoint_candidates.bool()
    valid_mask = endpoint_valid.bool()
    if torch.any(candidate_mask_all ^ valid_mask):
        raise ValueError("endpoint-side candidate and valid masks must have identical support")
    target_support = candidate_mask_all & valid_mask
    if torch.any(endpoint_target.bool() & ~target_support):
        raise ValueError(
            "endpoint-side targets must mark the base only at valid candidate endpoints"
        )
    if torch.any(target_support & (cilium_instances == 0)):
        raise ValueError("endpoint-side candidate endpoints must belong to cilium instances")

    device = cilium_instances.device
    batch_indices: list[int] = []
    cilium_id_list: list[int] = []
    coord_pairs: list[list[list[int]]] = []
    labels: list[int] = []

    for batch_index in range(int(cilium_instances.shape[0])):
        for cilium_id in torch.unique(cilium_instances[batch_index]):
            cid = int(cilium_id.item())
            if cid == 0:
                continue
            candidate_mask = (
                (cilium_instances[batch_index] == cilium_id)
                & candidate_mask_all[batch_index]
                & valid_mask[batch_index]
            )
            coords = torch.nonzero(candidate_mask, as_tuple=False)
            if coords.numel() == 0:
                continue
            if coords.shape[0] != 2:
                raise ValueError(
                    "endpoint-side targets must have exactly two valid "
                    f"candidate endpoints per supervised cilium, got {coords.shape[0]}"
                )
            target_flags = endpoint_target[batch_index].bool()[coords[:, 0], coords[:, 1]]
            if int(target_flags.sum().item()) != 1:
                raise ValueError(
                    "endpoint-side targets must mark exactly one candidate as the base side"
                )
            batch_indices.append(batch_index)
            cilium_id_list.append(cid)
            coord_pairs.append(
                [
                    [int(coords[0, 0].item()), int(coords[0, 1].item())],
                    [int(coords[1, 0].item()), int(coords[1, 1].item())],
                ]
            )
            labels.append(int(torch.nonzero(target_flags, as_tuple=False)[0].item()))

    if not batch_indices:
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0, 2, 2), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    return (
        torch.tensor(batch_indices, dtype=torch.long, device=device),
        torch.tensor(cilium_id_list, dtype=torch.int32, device=device),
        torch.tensor(coord_pairs, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def endpoint_side_base_loss(
    base_logits: torch.Tensor,
    cilium_instances: torch.Tensor,
    endpoint_candidates: torch.Tensor | None,
    endpoint_target: torch.Tensor | None,
    endpoint_valid: torch.Tensor | None,
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
    endpoint_batch_idx: torch.Tensor | None = None,
    endpoint_cilium_ids: torch.Tensor | None = None,
    endpoint_coords: torch.Tensor | None = None,
    endpoint_side_targets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-way cross-entropy over pooled candidate endpoints of each supervised cilium.

    Parameters
    ----------
    base_logits : torch.Tensor
        Base-head output, ``(B, 1, H, W)``.
    cilium_instances : torch.Tensor
        Integer instance labels, ``(B, H, W)``.
    endpoint_candidates, endpoint_target, endpoint_valid : torch.Tensor | None
        Dense ``(B, H, W)`` endpoint masks; required when the pre-extracted
        tensors are omitted.
    pool_radius : int
        Half-width of the pooling window; see :func:`pool_endpoint_logits_torch`.
    endpoint_batch_idx, endpoint_cilium_ids, endpoint_coords, endpoint_side_targets : torch.Tensor | None
        Pre-extracted endpoint tensors in the layout
        :func:`extract_endpoint_pairs_from_masks` returns, supplied by the
        dataloader. All four or none.

    Returns
    -------
    torch.Tensor
        Scalar loss. ``0`` (as ``base_logits.sum() * 0.0``, so the graph is
        kept) when no cilium is supervised.

    Raises
    ------
    ValueError
        If ``base_logits`` is not ``(B, 1, H, W)``, only some of the
        pre-extracted tensors are given, the dense masks are missing when
        they are needed, or :func:`extract_endpoint_pairs_from_masks` rejects
        the masks.

    Notes
    -----
    With ``s_i = (s_i0, s_i1)`` the pooled scores of cilium ``i``'s two
    endpoints (:func:`pool_endpoint_logits_torch`) used as two-class logits,
    and ``y_i`` in ``{0, 1}`` the index of its base-side endpoint::

        L_base = -(1/N) * sum_i log( exp(s_i,y_i) / (exp(s_i0) + exp(s_i1)) )

    the mean of :func:`torch.nn.functional.cross_entropy` over the ``N``
    supervised cilia of the batch. With the pre-extracted tensors the loss is
    one gather, masked local mean and cross-entropy on the device with no
    host synchronization; otherwise the pairs are validated and extracted
    from the dense masks first.
    """
    if base_logits.ndim != 4 or base_logits.shape[1] != 1:
        raise ValueError(
            "base endpoint-side loss expects logits with shape (B, 1, H, W), "
            f"got {tuple(base_logits.shape)!r}"
        )

    pre_extracted = (
        endpoint_batch_idx,
        endpoint_cilium_ids,
        endpoint_coords,
        endpoint_side_targets,
    )
    if all(tensor is not None for tensor in pre_extracted):
        batch_idx = endpoint_batch_idx
        cilium_ids = endpoint_cilium_ids
        coords = endpoint_coords
        labels = endpoint_side_targets
        assert batch_idx is not None and cilium_ids is not None
        assert coords is not None and labels is not None
    elif any(tensor is not None for tensor in pre_extracted):
        raise ValueError(
            "pre-extracted endpoint tensors must all be provided together or all omitted"
        )
    else:
        if endpoint_candidates is None or endpoint_target is None or endpoint_valid is None:
            raise ValueError(
                "dense endpoint masks are required when pre-extracted endpoint tensors are omitted"
            )
        batch_idx, cilium_ids, coords, labels = extract_endpoint_pairs_from_masks(
            cilium_instances, endpoint_candidates, endpoint_target, endpoint_valid
        )

    if int(batch_idx.shape[0]) == 0:
        return base_logits.sum() * 0.0
    pooled = pool_endpoint_logits_torch(
        base_logits,
        cilium_instances,
        batch_idx,
        cilium_ids,
        coords,
        pool_radius=pool_radius,
    )
    return F.cross_entropy(pooled, labels.to(device=base_logits.device, dtype=torch.long))


def compute_aux_head_losses(
    outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> dict[str, torch.Tensor]:
    """Compute the auxiliary-head scalar losses from head outputs and targets.

    Parameters
    ----------
    outputs : Mapping[str, torch.Tensor]
        The network's ``"base_heatmap"`` ``(B, 1, H, W)`` and
        ``"nucleus_distance"`` ``(B, 1, H, W)`` planes.
    targets : Mapping[str, torch.Tensor]
        Supervision from the multi-head dataloader: ``"cilium_instances"``
        ``(B, H, W)``, the dense ``"base_endpoint_*"`` masks and, when
        present, the pre-extracted ``"base_endpoint_batch_idx"``,
        ``"base_endpoint_cilium_ids"``, ``"base_endpoint_coords"`` and
        ``"base_endpoint_side_targets"``; ``"nucleus_distance"`` ``(B, H, W)``
        in pixels and the per-sample boolean ``"nucleus_distance_valid"``
        ``(B,)``.
    pool_radius : int
        Half-width of the endpoint pooling window.

    Returns
    -------
    dict[str, torch.Tensor]
        ``{"base": L_base, "nucleus_distance": L_nd}``. ``L_base`` is
        :func:`endpoint_side_base_loss`. ``L_nd`` is
        :func:`ciliascope.training.objectives.multitask_loss.masked_smooth_l1`
        (``beta = 1``) over every pixel of each sample whose
        ``nucleus_distance_valid`` is true, and ``0`` when either nucleus key
        is absent from ``targets``.

    Raises
    ------
    ValueError
        As :func:`endpoint_side_base_loss`.
    """
    height, width = targets["cilium_instances"].shape[-2:]
    base_loss = endpoint_side_base_loss(
        outputs["base_heatmap"],
        targets["cilium_instances"],
        targets.get("base_endpoint_candidates"),
        targets.get("base_endpoint_target"),
        targets.get("base_endpoint_valid"),
        pool_radius=pool_radius,
        endpoint_batch_idx=targets.get("base_endpoint_batch_idx"),
        endpoint_cilium_ids=targets.get("base_endpoint_cilium_ids"),
        endpoint_coords=targets.get("base_endpoint_coords"),
        endpoint_side_targets=targets.get("base_endpoint_side_targets"),
    )
    if "nucleus_distance" in targets and "nucleus_distance_valid" in targets:
        distance_loss = masked_smooth_l1(
            outputs["nucleus_distance"],
            targets["nucleus_distance"].unsqueeze(1),
            expand_sample_mask(targets["nucleus_distance_valid"], height, width),
        )
    else:
        distance_loss = outputs["nucleus_distance"].sum() * 0.0
    return {
        "base": base_loss,
        "nucleus_distance": distance_loss,
    }
