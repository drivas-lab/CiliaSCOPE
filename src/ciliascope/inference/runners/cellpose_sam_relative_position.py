"""Cellpose-SAM's relative-position attention term with its tables gathered once.

Cellpose-SAM's encoder is Segment Anything's ViT image encoder with global
attention in every block. Each block adds the decomposed relative-position
term of MViTv2 (Li et al. 2022) to its attention logits through
``segment_anything.modeling.image_encoder.add_decomposed_rel_pos``, which for
every block and every batch

1. gathers the height and width tables ``Rh`` and ``Rw`` from the block's
   learned ``rel_pos_h`` and ``rel_pos_w`` with a position index it builds on
   the host; on Apple's MPS backend that host-indexed gather of a device tensor
   took 99% of host time over a profiled ViT-L forward, and
2. adds the two terms out of place, writing two attention-sized temporaries of
   shape ``(B, q_h, q_w, k_h, k_w)``; on MPS that broadcast addition was 44% of
   the forward, more than all its linear layers.

:func:`install_cached_relative_position` replaces that function with one that
gathers each table once per learned table and query/key size, and adds both
terms into the attention logits in place, in the original order. Every output
element is the same floating-point operation on the same operands, so the
encoder output is bit-identical; on an Apple M3 Pro it takes about 4.8 s off a
2048 x 2048 field's 33 s nucleus pass. With gradients enabled (fine-tuning) the
original function runs, since in-place addition and cached tables do not belong
in a graph autograd differentiates.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable

import torch

_TableKey = tuple[int, int, int]
_TABLES: dict[_TableKey, tuple[weakref.ref, int, int, torch.dtype, torch.device, torch.Tensor]] = {}
"""Gathered tables keyed on ``(id(rel_pos), q_size, k_size)``.

An entry is used only while its weak reference still names the same tensor and
the tensor's version counter, storage address, dtype and device are unchanged:
an in-place update of the table (an optimizer step) moves its version counter,
a ``Module.to`` or ``load_state_dict`` gives it new storage or a new dtype, and
a reused ``id`` fails the weak reference, so each gathers afresh. A write through
``rel_pos.data`` moves none of these and would leave a stale table; neither
Cellpose, Segment Anything nor CiliaSCOPE writes the learned tables that way.
Comparing contents instead would stall the host on every block, the cost this
module exists to remove.
"""


def _gathered_table(
    q_size: int,
    k_size: int,
    rel_pos: torch.Tensor,
    get_rel_pos: Callable[[int, int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    try:
        version = rel_pos._version
    except RuntimeError:  # an inference-mode tensor keeps no version counter
        return get_rel_pos(q_size, k_size, rel_pos)
    key = (id(rel_pos), int(q_size), int(k_size))
    entry = _TABLES.get(key)
    if entry is not None:
        ref, cached_version, data_ptr, dtype, device, table = entry
        if (
            ref() is rel_pos
            and cached_version == version
            and data_ptr == rel_pos.data_ptr()
            and dtype == rel_pos.dtype
            and device == rel_pos.device
        ):
            return table
    table = get_rel_pos(q_size, k_size, rel_pos)
    _TABLES[key] = (
        weakref.ref(rel_pos, lambda _dead, key=key: _TABLES.pop(key, None)),
        version,
        rel_pos.data_ptr(),
        rel_pos.dtype,
        rel_pos.device,
        table,
    )
    return table


def cached_add_decomposed_rel_pos(
    original: Callable[..., torch.Tensor],
    get_rel_pos: Callable[[int, int, torch.Tensor], torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Wrap Segment Anything's ``add_decomposed_rel_pos`` to cache gathered position
    tables and add in place.

    Delegates unchanged to ``original`` when gradients are enabled, falls back to
    out-of-place addition if dtype promotion would occur, and stores ``original`` on
    ``.replaces``.
    """

    def add_decomposed_rel_pos(
        attn: torch.Tensor,
        q: torch.Tensor,
        rel_pos_h: torch.Tensor,
        rel_pos_w: torch.Tensor,
        q_size: tuple[int, int],
        k_size: tuple[int, int],
    ) -> torch.Tensor:
        if torch.is_grad_enabled():
            return original(attn, q, rel_pos_h, rel_pos_w, q_size, k_size)
        q_h, q_w = q_size
        k_h, k_w = k_size
        Rh = _gathered_table(q_h, k_h, rel_pos_h, get_rel_pos)
        Rw = _gathered_table(q_w, k_w, rel_pos_w, get_rel_pos)

        B, _, dim = q.shape
        r_q = q.reshape(B, q_h, q_w, dim)
        rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
        rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

        attn_5d = attn.view(B, q_h, q_w, k_h, k_w)
        if (
            torch.result_type(attn_5d, rel_h) != attn.dtype
            or torch.result_type(attn_5d, rel_w) != attn.dtype
        ):
            # An in-place add would round a promoted sum back to attn's dtype.
            return (attn_5d + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).view(
                B, q_h * q_w, k_h * k_w
            )
        attn_5d.add_(rel_h[:, :, :, :, None])
        attn_5d.add_(rel_w[:, :, :, None, :])
        return attn_5d.view(B, q_h * q_w, k_h * k_w)

    add_decomposed_rel_pos.replaces = original  # type: ignore[attr-defined]
    return add_decomposed_rel_pos


def install_cached_relative_position() -> None:
    """Idempotently replace
    ``segment_anything.modeling.image_encoder.add_decomposed_rel_pos`` with the
    cached implementation.
    """

    from segment_anything.modeling import image_encoder

    current = image_encoder.add_decomposed_rel_pos
    if getattr(current, "replaces", None) is not None:
        return
    image_encoder.add_decomposed_rel_pos = cached_add_decomposed_rel_pos(
        current, image_encoder.get_rel_pos
    )


__all__ = ["cached_add_decomposed_rel_pos", "install_cached_relative_position"]
