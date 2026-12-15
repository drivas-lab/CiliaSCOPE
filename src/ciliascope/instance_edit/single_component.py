"""Reduce a candidate object mask to one 8-connected component.

Object-backed instance masks must each occupy a single 8-connected
component. When a brush edit splits a candidate, this helper resolves
which component survives using the edit's intent (a prior footprint to
preserve, an overlap anchor to keep) rather than always keeping the
largest blob. Boolean masks in, boolean mask out.
"""

from __future__ import annotations

import numpy as np

from ciliascope.numerics.mask.connected_components import label


def reduce_to_single_component(
    full: np.ndarray,
    *,
    prior: np.ndarray | None,
    anchor: np.ndarray,
    keep_prior_whole: bool,
) -> np.ndarray:
    """Reduce a candidate object mask to one 8-connected component.

    A candidate that is already connected is returned unchanged. When an
    edit would split it:

    - An **erase** that splits the instance restores the prior footprint
      (the stray erase snaps back, so the overlap region survives) and
      keeps the component carrying the prior body, retaining any
      connected extension made in the same stroke. Genuinely dividing one
      instance is the split operation, not a brush gesture.
    - A **gain** that adds a detached piece keeps the component connected
      to the prior body, so a contiguous extension is retained and only
      the detached speck is dropped.
    - A brand-new object instance keeps the component carrying the
      overlap ``anchor`` (the largest if none overlaps it).
    """

    arr = np.asarray(full, dtype=bool)
    if not arr.any():
        return arr
    labelled, count = label(
        np.ascontiguousarray(arr, dtype=bool), 8
    )
    if count <= 1:
        # Already one blob: a contiguous gain or a boundary erase that only
        # shrinks the instance is kept as-is (reversibility relies on this).
        return arr
    prior_arr = None if prior is None else np.asarray(prior, dtype=bool)
    has_prior = prior_arr is not None and bool(prior_arr.any())
    if has_prior and keep_prior_whole:
        # An erase split the instance: restore the prior pixels it removed so the
        # split snaps back and the overlap survives, which also reconnects any
        # connected extension made in the same stroke. A detached speck stays its
        # own component and is dropped below.
        arr = arr | prior_arr
        labelled, count = label(
            np.ascontiguousarray(arr, dtype=bool), 8
        )
        if count <= 1:
            return arr
    # Keep the single component carrying the most "keep" weight: the prior body
    # (so connected growth stays and only a detached speck is dropped), or the
    # overlap anchor for a brand-new instance.
    keep_anchor = prior_arr if has_prior else (
        None if anchor is None else np.asarray(anchor, dtype=bool)
    )

    def _score(component_id: int) -> tuple[int, int]:
        component = labelled == component_id
        weight = 0 if keep_anchor is None else int((component & keep_anchor).sum())
        return (weight, int(component.sum()))

    best = max(range(1, count + 1), key=_score)
    return labelled == best
