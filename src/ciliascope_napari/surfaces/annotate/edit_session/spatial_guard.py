"""Spatial proximity guard for edit sessions.

When editing an existing instance, constrains brush strokes to a dilated
bounding box around the instance's footprint. Pixels changed outside the
envelope are reverted to their snapshot value on the next event-loop tick
(via ``QTimer.singleShot(0, ...)``), because napari fires ``events.paint``
BEFORE updating ``layer.data`` and the correction cannot run synchronously
in the paint handler.

This class is the shell: it owns timing (deferred check, re-entrancy
coalescing) and a growing envelope. The mask-transform math is the
headless core in ``ciliascope.instance_edit.envelope_guard``; the guard
computes the correction through it and hands the result to an injected
``apply_correction`` callback -- the coordinator's single in-session
mask-correction path -- rather than writing the layer itself. The
envelope grows monotonically as the instance grows so a legitimate
extension of the instance is not reverted as if it were a stray stroke.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ciliascope.instance_edit.envelope_guard import (
    Bbox,
    compute_envelope_bbox,
    revert_outside_envelope,
    union_bbox,
)


class SpatialProximityGuard:
    """Reverts mask edits outside a dilated bounding box of an instance.

    The guard operates in deferred mode: call ``schedule_check()`` from
    the paint event handler, and the actual correction runs on the next
    event-loop iteration via a provided ``defer_fn`` (typically
    ``QTimer.singleShot(0, fn)``). A correction is applied through the
    injected ``apply_correction`` callback, which is the coordinator's
    single path for an automatic in-session mask correction.
    """

    def __init__(
        self,
        *,
        layer: Any,
        instance_id: int,
        snapshot: np.ndarray,
        apply_correction: Callable[[np.ndarray, int], None],
        margin_px: int,
        defer_fn: Any = None,
    ) -> None:
        self._layer = layer
        self._instance_id = instance_id
        self._snapshot = snapshot
        self._apply_correction = apply_correction
        self._margin_px = margin_px
        self._defer_fn = defer_fn
        self._correcting = False
        self._check_pending = False
        self._envelope_bbox = compute_envelope_bbox(
            snapshot, instance_id, margin_px
        )

    @property
    def guard_bbox(self) -> Bbox | None:
        return self._envelope_bbox

    def schedule_check(self) -> None:
        """Schedule a deferred guard correction on the next event loop tick."""
        if self._correcting or self._check_pending:
            return
        self._check_pending = True
        if self._defer_fn is not None:
            self._defer_fn(self._run_check)
        else:
            self._run_check()

    def run_check_sync(self) -> int:
        """Run the guard check synchronously. Returns number of pixels reverted."""
        return self._run_check()

    def _run_check(self) -> int:
        self._check_pending = False
        if self._envelope_bbox is None:
            return 0
        self._correcting = True
        try:
            corrected, count = revert_outside_envelope(
                data=self._layer.data,
                snapshot=self._snapshot,
                instance_id=self._instance_id,
                envelope_bbox=self._envelope_bbox,
                margin_px=self._margin_px,
            )
            if count:
                self._apply_correction(corrected, count)
            # Grow the envelope to track legitimate in-envelope extension
            # (strays are already reverted in ``corrected``), so a later
            # stroke can extend the instance further without the growth
            # being reverted. Union keeps the envelope monotonic across the
            # session.
            self._envelope_bbox = union_bbox(
                self._envelope_bbox,
                compute_envelope_bbox(
                    corrected, self._instance_id, self._margin_px
                ),
            )
            return count
        finally:
            self._correcting = False
