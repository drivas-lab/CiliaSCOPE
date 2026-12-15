"""Knowledge-distillation loss for the privileged-pericentrin student.

A two-channel student is trained to match a three-channel teacher that saw the
pericentrin plane. The student minimises its own supervised loss plus a
distillation term that pulls its outputs toward the teacher's precomputed
logits. This module computes the distillation term; the student's supervised
segmentation and base losses are the multi-head objective
(:mod:`ciliascope.training.objectives.aux_heads_loss`), and the trainer
combines them.

Notes
-----
Both heads are distilled. The segmentation head is a two-class
(background/cilium) softmax head distilled by the temperature-softened KL of
:func:`segmentation_distillation_loss`. The base head has two distillation
forms, and every caller names the one it trains (:data:`DENSE_BASE_DISTILLATION`
or :data:`ENDPOINT_BASE_DISTILLATION`); neither is a default:

- dense per-pixel (:func:`dense_base_distillation_loss`): every in-field pixel
  of a teacher-covered field is matched, including cilia that carry no
  labelled base and the background between cilia, so the student imitates the
  teacher's whole base map. The total is the segmentation term plus this
  term, one to one.
- pairwise endpoint (:func:`endpoint_base_distillation_loss`): only the two
  pooled centreline endpoints of each cilium whose base end is labelled are
  compared. The total weights it by the supervised base-head weight.

The total for each form is in :func:`knowledge_distillation_loss`.

"In-field" excludes the zero-padded border a patch acquires where it runs past
its field, and every pixel of a case whose store entry is marked as having no
teacher. The teacher store reads zero logits there, a uniform target the
teacher never produced. On a patch wholly inside a teacher-covered field the
in-field mean is the mean over every pixel of the patch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ciliascope.training.objectives.aux_heads_loss import (
    DEFAULT_ENDPOINT_POOL_RADIUS,
    pool_endpoint_logits_torch,
)

#: Recommended default hyperparameters, recorded as provenance. The temperature
#: softens the teacher's targets; the weight balances the distillation term against
#: the student's ordinary supervised loss at order one.
DEFAULT_DISTILLATION_TEMPERATURE: float = 2.0
DEFAULT_DISTILLATION_WEIGHT: float = 1.0

#: The base head distilled pixel by pixel over the in-field patch, summed one to one
#: with the segmentation term.
DENSE_BASE_DISTILLATION: str = "dense_per_pixel_binary_kl"
#: The base head distilled as a two-way softmax over the pooled endpoints of each
#: cilium with a labelled base, weighted by the supervised base-head weight.
ENDPOINT_BASE_DISTILLATION: str = "pairwise_endpoint_softmax_kl"
BASE_DISTILLATION_FORMS: tuple[str, ...] = (DENSE_BASE_DISTILLATION, ENDPOINT_BASE_DISTILLATION)

#: A pixel is in-field when its validity-mask value is at least this. The mask is
#: exactly 0 or 1 after a dihedral crop, but the continuous rotation and scaling
#: resample it bilinearly together with the teacher logits, so a pixel next to the
#: field edge gets a fractional value and a teacher logit blended with the zero
#: padding outside the field. Only pixels whose bilinear neighbours all lie in-field
#: (value 1 up to float32 rounding of the interpolation weights) carry a teacher
#: logit that is the teacher's own.
IN_FIELD_MASK_MIN: float = 1.0 - 1e-3


def _validate_temperature(temperature: float) -> float:
    value = float(temperature)
    if not value > 0.0:
        raise ValueError(f"distillation temperature must be positive, got {temperature!r}")
    return value


def _validate_base_form(base_form: str) -> str:
    if base_form not in BASE_DISTILLATION_FORMS:
        raise ValueError(
            f"base_form must be one of {list(BASE_DISTILLATION_FORMS)}, got {base_form!r}"
        )
    return base_form


def _finest(seg_output: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    """The full-resolution segmentation logits, whether or not deep supervision is on."""
    if isinstance(seg_output, (list, tuple)):
        return seg_output[0]
    return seg_output


def _in_field_mean(
    per_position: torch.Tensor, valid_mask: torch.Tensor | None, anchor: torch.Tensor
) -> torch.Tensor:
    """Mean of ``per_position`` ``(B, H, W)`` over the pixels ``valid_mask`` marks in-field.

    ``valid_mask`` is ``(B, H, W)`` or ``(B, 1, H, W)``, in-field where it is at
    least :data:`IN_FIELD_MASK_MIN`; ``None`` averages over every pixel. Out-of-field pixels are left out of the
    numerator and the denominator, so they receive exactly zero gradient. With no
    in-field pixel the mean is a zero that still carries ``anchor``'s graph.
    """
    if valid_mask is None:
        return per_position.mean()
    mask = valid_mask
    if mask.ndim == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.shape != per_position.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} does not match spatial shape "
            f"{tuple(per_position.shape)}"
        )
    valid_f = (mask >= IN_FIELD_MASK_MIN).to(dtype=per_position.dtype, device=per_position.device)
    denom = valid_f.sum()
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    return torch.where(
        denom > 0, (per_position * valid_f).sum() / safe_denom, anchor.sum() * 0.0
    )


def _single_plane(logits: torch.Tensor, name: str) -> torch.Tensor:
    """``(B, 1, H, W)`` or ``(B, H, W)`` base logits as ``(B, 1, H, W)``."""
    if logits.ndim == 3:
        return logits.unsqueeze(1)
    if logits.ndim == 4 and logits.shape[1] == 1:
        return logits
    raise ValueError(f"{name} must be (B, 1, H, W) or (B, H, W); got {tuple(logits.shape)}")


def segmentation_distillation_loss(
    student_logits: torch.Tensor | list[torch.Tensor],
    teacher_logits: torch.Tensor,
    temperature: float = DEFAULT_DISTILLATION_TEMPERATURE,
    *,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """``T^2 * KL(softmax(teacher/T) || softmax(student/T))`` over in-field pixels.

    Parameters
    ----------
    student_logits : torch.Tensor | list[torch.Tensor]
        Student segmentation logits ``(B, C, H, W)``; with deep supervision a
        list whose first entry, the full-resolution output, is used.
    teacher_logits : torch.Tensor
        Teacher logits of the same shape.
    temperature : float
        Softening temperature ``T > 0``.
    valid_mask : torch.Tensor | None
        ``(B, H, W)`` or ``(B, 1, H, W)``: ``1`` inside the original field,
        ``0`` in zero-padded borders and in cases without a teacher; a pixel
        is in-field where the value is at least :data:`IN_FIELD_MASK_MIN`.
        ``None`` averages over every pixel.

    Returns
    -------
    torch.Tensor
        Scalar loss; a graph-carrying zero when no pixel is in-field.

    Raises
    ------
    ValueError
        If ``T`` is not positive, the student and teacher shapes differ, or
        ``valid_mask`` does not match ``(B, H, W)``.

    Notes
    -----
    With ``p_t = softmax(z_t / T)`` and ``p_s = softmax(z_s / T)`` over the
    class axis, per pixel ``x``::

        kl(x) = sum_c p_t,c(x) * (log p_t,c(x) - log p_s,c(x))
        L_seg_kd = T^2 * sum_{x in-field} kl(x) / count(in-field)

    averaged over the in-field pixels of the whole batch. Out-of-field pixels
    are left out of numerator and denominator, so they receive exactly zero
    gradient. The ``T^2`` factor restores the soft-target gradient to the
    scale of the hard-label gradient, so the distillation weight is
    comparable across temperatures. The loss is zero when the two logits are
    equal up to a per-pixel additive constant, which softmax removes.
    """
    temp = _validate_temperature(temperature)
    student = _finest(student_logits)
    if student.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher segmentation logits must share shape; got "
            f"{tuple(student.shape)} and {tuple(teacher_logits.shape)}"
        )
    student_log_prob = F.log_softmax(student / temp, dim=1)
    teacher_prob = F.softmax(teacher_logits / temp, dim=1)
    teacher_log_prob = F.log_softmax(teacher_logits / temp, dim=1)
    per_position = (teacher_prob * (teacher_log_prob - student_log_prob)).sum(dim=1)
    return (temp * temp) * _in_field_mean(per_position, valid_mask, student)


def dense_base_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = DEFAULT_DISTILLATION_TEMPERATURE,
    *,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """``T^2 * KL(sigmoid(teacher/T) || sigmoid(student/T))`` per pixel, over in-field pixels.

    Parameters
    ----------
    student_logits, teacher_logits : torch.Tensor
        Base-head logits, ``(B, 1, H, W)`` or ``(B, H, W)``, of equal shape.
    temperature : float
        Softening temperature ``T > 0``.
    valid_mask : torch.Tensor | None
        In-field mask as in :func:`segmentation_distillation_loss`; ``None``
        averages over every pixel.

    Returns
    -------
    torch.Tensor
        Scalar loss; a graph-carrying zero when no pixel is in-field.

    Raises
    ------
    ValueError
        If ``T`` is not positive, the shapes differ or are not one plane, or
        ``valid_mask`` does not match ``(B, H, W)``.

    Notes
    -----
    The base head is one logit per pixel, so each pixel contributes the KL
    between the teacher's and the student's temperature-softened Bernoulli,
    summed over the two outcomes. With ``p_t = sigmoid(z_t / T)`` and
    ``p_s = sigmoid(z_s / T)``::

        kl(x) = p_t (log p_t - log p_s) + (1 - p_t)(log(1 - p_t) - log(1 - p_s))
        L_base_kd = T^2 * sum_{x in-field} kl(x) / count(in-field)

    The logarithms are evaluated as ``logsigmoid(z / T)`` and
    ``logsigmoid(-z / T)``, which stay finite where the sigmoid saturates.
    Every in-field pixel counts, whether or not it lies on a cilium with a
    labelled base. The loss is zero when the logits are equal.
    """
    temp = _validate_temperature(temperature)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher base logits must share shape; got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    ts = _single_plane(teacher_logits, "teacher_logits")[:, 0] / temp
    ss = _single_plane(student_logits, "student_logits")[:, 0] / temp
    # For a logit z, log sigmoid(z) = logsigmoid(z) and log(1 - sigmoid(z)) =
    # logsigmoid(-z), which stay finite where sigmoid saturates. The KL of two
    # Bernoullis with teacher probability p_t is
    #   p_t (log p_t - log p_s) + (1 - p_t)(log(1 - p_t) - log(1 - p_s)).
    p_t = torch.sigmoid(ts)
    per_pixel = p_t * (F.logsigmoid(ts) - F.logsigmoid(ss)) + (1.0 - p_t) * (
        F.logsigmoid(-ts) - F.logsigmoid(-ss)
    )
    return (temp * temp) * _in_field_mean(per_pixel, valid_mask, student_logits)


def _extract_candidate_endpoint_pairs(
    cilium_instances: torch.Tensor,
    base_endpoint_candidates: torch.Tensor,
    base_endpoint_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(batch_idx, cilium_ids, coords)`` for valid non-truncated cilia.

    A cilium is kept when exactly two of its pixels are both candidate and
    valid; others are skipped without error.
    """
    cand = base_endpoint_candidates.bool()
    valid = base_endpoint_valid.bool()
    device = cilium_instances.device
    batch_indices: list[int] = []
    cilium_id_list: list[int] = []
    coord_pairs: list[list[list[int]]] = []
    for batch_index in range(int(cilium_instances.shape[0])):
        for cilium_id in torch.unique(cilium_instances[batch_index]):
            cid = int(cilium_id.item())
            if cid == 0:
                continue
            mask = (cilium_instances[batch_index] == cilium_id) & cand[batch_index] & valid[batch_index]
            coords = torch.nonzero(mask, as_tuple=False)
            if coords.shape[0] != 2:
                continue
            batch_indices.append(batch_index)
            cilium_id_list.append(cid)
            coord_pairs.append(
                [
                    [int(coords[0, 0].item()), int(coords[0, 1].item())],
                    [int(coords[1, 0].item()), int(coords[1, 1].item())],
                ]
            )
    if not batch_indices:
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0, 2, 2), dtype=torch.long, device=device),
        )
    return (
        torch.tensor(batch_indices, dtype=torch.long, device=device),
        torch.tensor(cilium_id_list, dtype=torch.long, device=device),
        torch.tensor(coord_pairs, dtype=torch.long, device=device),
    )


def endpoint_base_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = DEFAULT_DISTILLATION_TEMPERATURE,
    *,
    valid_mask: torch.Tensor | None,
    cilium_instances: torch.Tensor,
    base_endpoint_candidates: torch.Tensor | None = None,
    base_endpoint_valid: torch.Tensor | None = None,
    endpoint_batch_idx: torch.Tensor | None = None,
    endpoint_cilium_ids: torch.Tensor | None = None,
    endpoint_coords: torch.Tensor | None = None,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> torch.Tensor:
    """Pairwise endpoint softmax KL over the cilia whose base end is labelled.

    Parameters
    ----------
    student_logits, teacher_logits : torch.Tensor
        Base-head logits, ``(B, 1, H, W)`` or ``(B, H, W)``, of equal shape.
    temperature : float
        Softening temperature ``T > 0``.
    valid_mask : torch.Tensor | None
        In-field mask, ``(B, H, W)`` or ``(B, 1, H, W)``; a cilium with
        either endpoint below :data:`IN_FIELD_MASK_MIN` is dropped. ``None``
        keeps every cilium.
    cilium_instances : torch.Tensor
        Integer instance labels, ``(B, H, W)``.
    base_endpoint_candidates, base_endpoint_valid : torch.Tensor | None
        Dense endpoint maps, which mark endpoints only on cilia with base
        evidence; read when the pre-extracted tensors are not all given.
    endpoint_batch_idx, endpoint_cilium_ids, endpoint_coords : torch.Tensor | None
        Pre-extracted endpoint pairs in the layout of
        :func:`ciliascope.training.objectives.aux_heads_loss.extract_endpoint_pairs_from_masks`;
        used when all three are given.
    pool_radius : int
        Half-width of the endpoint pooling window in pixels.

    Returns
    -------
    torch.Tensor
        Scalar loss; ``student_logits.sum() * 0.0`` when no cilium remains.

    Raises
    ------
    ValueError
        If ``T`` is not positive, the shapes differ or are not one plane,
        neither the pre-extracted tensors nor both dense maps are given, or
        ``valid_mask`` is neither 3-D nor ``(B, 1, H, W)``.

    Notes
    -----
    With ``z_t,k`` and ``z_s,k`` (``k = 0, 1``) the teacher's and student's
    pooled endpoint scores for cilium ``i``, from the same masked
    local-neighbourhood pooling as supervised training and inference
    (:func:`ciliascope.training.objectives.aux_heads_loss.pool_endpoint_logits_torch`)::

        L_i = KL(softmax([z_t,0, z_t,1] / T) || softmax([z_s,0, z_s,1] / T))
        L_endpoint_kd = T^2 * (1/N) * sum_i L_i

    the mean over the ``N`` kept cilia. The term is invariant to background
    values and to any per-cilium additive offset in either logit map, and is
    zero on a patch with no kept cilium.
    """
    temp = _validate_temperature(temperature)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher base logits must share shape; got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    student_4d = _single_plane(student_logits, "student_logits")
    teacher_4d = _single_plane(teacher_logits, "teacher_logits")

    if (
        endpoint_batch_idx is not None
        and endpoint_cilium_ids is not None
        and endpoint_coords is not None
    ):
        batch_idx = endpoint_batch_idx.to(device=student_4d.device, dtype=torch.long)
        cilium_ids = endpoint_cilium_ids.to(device=student_4d.device, dtype=torch.long)
        coords = endpoint_coords.to(device=student_4d.device, dtype=torch.long)
    else:
        if base_endpoint_candidates is None or base_endpoint_valid is None:
            raise ValueError(
                "endpoint_base_distillation_loss requires either pre-extracted endpoint "
                "index tensors or (base_endpoint_candidates, base_endpoint_valid)"
            )
        batch_idx, cilium_ids, coords = _extract_candidate_endpoint_pairs(
            cilium_instances, base_endpoint_candidates, base_endpoint_valid
        )
        batch_idx = batch_idx.to(device=student_4d.device)
        cilium_ids = cilium_ids.to(device=student_4d.device)
        coords = coords.to(device=student_4d.device)

    if batch_idx.numel() == 0:
        return student_logits.sum() * 0.0

    if valid_mask is not None:
        vm = valid_mask.to(device=student_4d.device)
        if vm.ndim == 4 and vm.shape[1] == 1:
            vm = vm[:, 0]
        elif vm.ndim != 3:
            raise ValueError(
                f"valid_mask must be (B, 1, H, W) or (B, H, W); got {tuple(valid_mask.shape)}"
            )
        v0 = vm[batch_idx, coords[:, 0, 0], coords[:, 0, 1]] >= IN_FIELD_MASK_MIN
        v1 = vm[batch_idx, coords[:, 1, 0], coords[:, 1, 1]] >= IN_FIELD_MASK_MIN
        keep = v0 & v1
        if not bool(keep.any()):
            return student_logits.sum() * 0.0
        batch_idx = batch_idx[keep]
        cilium_ids = cilium_ids[keep]
        coords = coords[keep]

    instances = cilium_instances.to(device=student_4d.device)
    student_pairs = pool_endpoint_logits_torch(
        student_4d, instances, batch_idx, cilium_ids, coords, pool_radius=pool_radius
    )
    teacher_pairs = pool_endpoint_logits_torch(
        teacher_4d, instances, batch_idx, cilium_ids, coords, pool_radius=pool_radius
    )

    t_scaled = teacher_pairs / temp
    s_scaled = student_pairs / temp
    p_t = F.softmax(t_scaled, dim=1)
    log_p_t = F.log_softmax(t_scaled, dim=1)
    log_p_s = F.log_softmax(s_scaled, dim=1)
    per_cilium = (p_t * (log_p_t - log_p_s)).sum(dim=1)
    return (temp * temp) * per_cilium.mean()


def knowledge_distillation_loss(
    student_seg_logits: torch.Tensor | list[torch.Tensor],
    teacher_seg_logits: torch.Tensor,
    student_base_logits: torch.Tensor,
    teacher_base_logits: torch.Tensor,
    temperature: float = DEFAULT_DISTILLATION_TEMPERATURE,
    *,
    base_form: str,
    valid_mask: torch.Tensor | None,
    base_kd_weight: float | None = None,
    cilium_instances: torch.Tensor | None = None,
    base_endpoint_candidates: torch.Tensor | None = None,
    base_endpoint_valid: torch.Tensor | None = None,
    endpoint_batch_idx: torch.Tensor | None = None,
    endpoint_cilium_ids: torch.Tensor | None = None,
    endpoint_coords: torch.Tensor | None = None,
    pool_radius: int = DEFAULT_ENDPOINT_POOL_RADIUS,
) -> dict[str, torch.Tensor]:
    """Both distillation terms and their total, as ``{"seg_kd", "base_kd", "total"}``.

    ``total`` is what the trainer multiplies by the distillation weight and
    adds to the student's supervised loss.

    Parameters
    ----------
    student_seg_logits, teacher_seg_logits
        As in :func:`segmentation_distillation_loss`.
    student_base_logits, teacher_base_logits : torch.Tensor
        Base-head logits, as in :func:`dense_base_distillation_loss`.
    temperature : float
        Softening temperature ``T > 0``, shared by both terms.
    base_form : str
        :data:`DENSE_BASE_DISTILLATION` or :data:`ENDPOINT_BASE_DISTILLATION`;
        names the base term and fixes how the two terms are summed.
    valid_mask : torch.Tensor | None
        In-field mask, shared by both terms.
    base_kd_weight : float | None
        Weight of the endpoint base term; required, and non-negative, for the
        endpoint form, refused by the dense form.
    cilium_instances, base_endpoint_candidates, base_endpoint_valid, endpoint_batch_idx, endpoint_cilium_ids, endpoint_coords
        Endpoint inputs of :func:`endpoint_base_distillation_loss`;
        ``cilium_instances`` is required for the endpoint form. The dense
        form refuses every one of them rather than ignoring it.
    pool_radius : int
        Half-width of the endpoint pooling window.

    Returns
    -------
    dict[str, torch.Tensor]
        ``seg_kd``, ``base_kd`` and ``total``, where ``total`` is
        ``seg_kd + base_kd`` for the dense form and
        ``seg_kd + base_kd_weight * base_kd`` for the endpoint form.

    Raises
    ------
    ValueError
        If ``base_form`` is unknown; for the dense form, if any endpoint
        input or ``base_kd_weight`` is given; for the endpoint form, if
        ``base_kd_weight`` or ``cilium_instances`` is missing or the weight is
        negative; or as the term functions.
    """
    form = _validate_base_form(base_form)
    seg_kd = segmentation_distillation_loss(
        student_seg_logits, teacher_seg_logits, temperature, valid_mask=valid_mask
    )
    if form == DENSE_BASE_DISTILLATION:
        endpoint_inputs = {
            "base_kd_weight": base_kd_weight,
            "cilium_instances": cilium_instances,
            "base_endpoint_candidates": base_endpoint_candidates,
            "base_endpoint_valid": base_endpoint_valid,
            "endpoint_batch_idx": endpoint_batch_idx,
            "endpoint_cilium_ids": endpoint_cilium_ids,
            "endpoint_coords": endpoint_coords,
        }
        supplied = sorted(name for name, value in endpoint_inputs.items() if value is not None)
        if supplied:
            raise ValueError(
                f"the dense base distillation reads no {supplied}; it matches every "
                "in-field pixel and sums with the segmentation term one to one"
            )
        base_kd = dense_base_distillation_loss(
            student_base_logits, teacher_base_logits, temperature, valid_mask=valid_mask
        )
        return {"seg_kd": seg_kd, "base_kd": base_kd, "total": seg_kd + base_kd}

    if base_kd_weight is None:
        raise ValueError("the endpoint base distillation requires base_kd_weight")
    if cilium_instances is None:
        raise ValueError("the endpoint base distillation requires cilium_instances")
    bw = float(base_kd_weight)
    if bw < 0.0:
        raise ValueError(f"base_kd_weight must be non-negative, got {base_kd_weight!r}")
    base_kd = endpoint_base_distillation_loss(
        student_base_logits,
        teacher_base_logits,
        temperature,
        valid_mask=valid_mask,
        cilium_instances=cilium_instances,
        base_endpoint_candidates=base_endpoint_candidates,
        base_endpoint_valid=base_endpoint_valid,
        endpoint_batch_idx=endpoint_batch_idx,
        endpoint_cilium_ids=endpoint_cilium_ids,
        endpoint_coords=endpoint_coords,
        pool_radius=pool_radius,
    )
    return {"seg_kd": seg_kd, "base_kd": base_kd, "total": seg_kd + bw * base_kd}


def distillation_provenance(
    temperature: float = DEFAULT_DISTILLATION_TEMPERATURE,
    weight: float = DEFAULT_DISTILLATION_WEIGHT,
    *,
    base_form: str,
    base_kd_weight: float | None = None,
) -> dict[str, object]:
    """The distillation hyperparameters and loss form as a provenance record.

    Parameters
    ----------
    temperature : float
        Softening temperature, validated positive.
    weight : float
        Distillation weight the trainer applies to ``total``.
    base_form : str
        :data:`DENSE_BASE_DISTILLATION` or :data:`ENDPOINT_BASE_DISTILLATION`.
    base_kd_weight : float | None
        Weight the endpoint form multiplies its base term by, required for
        that form; the dense form sums its two terms one to one and refuses a
        weight.

    Returns
    -------
    dict[str, object]
        The keys ``mechanism``, ``temperature``, ``distillation_weight``,
        ``temperature_squared_scaling``, ``base_kd_mode``,
        ``seg_kd_masked_in_field``, ``matched_logits``, ``base_kd_weight``
        (``1.0`` for the dense form) and ``method``; the dense form adds
        ``base_kd_masked_in_field``.

    Raises
    ------
    ValueError
        If ``base_form`` is unknown, ``temperature`` is not positive, the
        dense form is given a ``base_kd_weight``, or the endpoint form is not.
    """
    form = _validate_base_form(base_form)
    record: dict[str, object] = {
        "mechanism": "offline_logit_generalized_distillation",
        "temperature": _validate_temperature(temperature),
        "distillation_weight": float(weight),
        "temperature_squared_scaling": True,
        "base_kd_mode": form,
        "seg_kd_masked_in_field": True,
    }
    if form == DENSE_BASE_DISTILLATION:
        if base_kd_weight is not None:
            raise ValueError(
                "the dense base distillation sums with the segmentation term one to one; "
                f"it takes no base_kd_weight, got {base_kd_weight!r}"
            )
        record.update(
            {
                "matched_logits": ["segmentation", "base_heatmap"],
                "base_kd_weight": 1.0,
                "base_kd_masked_in_field": True,
                "method": [
                    "generalized distillation (soft-target KL)",
                    "multi-modal-teacher to mono-modal-student segmentation knowledge distillation",
                    "dense per-pixel binary KL on the base heatmap over in-field pixels",
                ],
            }
        )
        return record
    if base_kd_weight is None:
        raise ValueError("the endpoint base distillation's provenance requires base_kd_weight")
    record.update(
        {
            "matched_logits": ["segmentation", "base_endpoint_pair"],
            "base_kd_weight": float(base_kd_weight),
            "method": [
                "generalized distillation (soft-target KL)",
                "multi-modal-teacher to mono-modal-student segmentation knowledge distillation",
                "shift-invariant pairwise endpoint softmax KL over valid non-truncated cilia",
            ],
        }
    )
    return record
