"""Undo history for instance-mask edits.

Each undo entry stores affected coordinates and former labels. Memory
accounting covers these arrays, so the cost scales with edited pixels.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from ciliascope.data.labels import foreground_labels
from ciliascope.state.registries.basal_body_registry import BasalBodySessionSnapshotToken
from ciliascope.state.registries.link_registry import LinkSessionSnapshotToken


@dataclass(frozen=True)
class LabelDelta:
    """Prior labels at flattened ``int64`` ``(rows, cols)`` coordinates plus total byte
    count (``nbytes``) of the three arrays.
    """

    rows: np.ndarray
    cols: np.ndarray
    prior: np.ndarray
    nbytes: int

    @classmethod
    def from_pixel_change(
        cls,
        mask: np.ndarray,
        coords: tuple[np.ndarray, np.ndarray] | tuple[Iterable[int], Iterable[int]],
    ) -> LabelDelta:
        """Snapshot copied labels from ``mask`` at flattened ``int64`` ``coords``.
        Raises ``ValueError`` if row and column counts differ.
        """
        rows = np.asarray(coords[0], dtype=np.int64).reshape(-1)
        cols = np.asarray(coords[1], dtype=np.int64).reshape(-1)
        if rows.shape != cols.shape:
            raise ValueError(
                "coords[0] and coords[1] must have the same shape; got "
                f"{rows.shape} vs {cols.shape}"
            )
        prior = np.asarray(mask[rows, cols]).astype(mask.dtype, copy=True)
        nbytes = int(rows.nbytes + cols.nbytes + prior.nbytes)
        return cls(rows=rows, cols=cols, prior=prior, nbytes=nbytes)

    @classmethod
    def from_array_diff(
        cls,
        prior: np.ndarray,
        new: np.ndarray,
    ) -> LabelDelta:
        """Snapshot prior labels at every coordinate where ``prior != new``. Raises
        ``ValueError`` if shapes differ or masks are not 2-D.
        """
        if prior.shape != new.shape:
            raise ValueError(
                "from_array_diff: shape mismatch "
                f"{prior.shape} vs {new.shape}"
            )
        rows_arr, cols_arr = np.nonzero(prior != new)
        rows = np.asarray(rows_arr, dtype=np.int64)
        cols = np.asarray(cols_arr, dtype=np.int64)
        if rows.size == 0:
            prior_values = np.empty(0, dtype=prior.dtype)
        else:
            prior_values = prior[rows, cols].astype(prior.dtype, copy=True)
        nbytes = int(rows.nbytes + cols.nbytes + prior_values.nbytes)
        return cls(rows=rows, cols=cols, prior=prior_values, nbytes=nbytes)

    @classmethod
    def from_prior_values(
        cls,
        coords: tuple[np.ndarray, np.ndarray] | tuple[Iterable[int], Iterable[int]],
        prior_values: np.ndarray | Iterable[int],
    ) -> LabelDelta:
        """Build a delta from edit-order ``(coords, prior_values)``, retaining only the
        first value for each distinct ``(row, col)`` pixel. Raises ``ValueError`` if
        flattened shapes differ.
        """
        rows = np.asarray(coords[0], dtype=np.int64).reshape(-1)
        cols = np.asarray(coords[1], dtype=np.int64).reshape(-1)
        prior = np.asarray(prior_values).reshape(-1)
        if rows.shape != cols.shape or rows.shape != prior.shape:
            raise ValueError(
                "rows, cols, and prior_values must have the same flat shape; "
                f"got {rows.shape}, {cols.shape}, and {prior.shape}"
            )
        if rows.size == 0:
            nbytes = int(rows.nbytes + cols.nbytes + prior.nbytes)
            return cls(rows=rows, cols=cols, prior=prior.copy(), nbytes=nbytes)
        seen: set[tuple[int, int]] = set()
        keep: list[int] = []
        for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
            key = (int(row), int(col))
            if key in seen:
                continue
            seen.add(key)
            keep.append(index)
        if len(keep) != rows.size:
            indices = np.asarray(keep, dtype=np.int64)
            rows = rows[indices]
            cols = cols[indices]
            prior = prior[indices]
        else:
            prior = prior.copy()
        nbytes = int(rows.nbytes + cols.nbytes + prior.nbytes)
        return cls(rows=rows, cols=cols, prior=prior, nbytes=nbytes)

    def restore(self, mask: np.ndarray) -> None:
        """Write the recorded prior labels back into ``mask`` in place."""
        mask[self.rows, self.cols] = self.prior


@dataclass(frozen=True)
class AnnotationEditDelta:
    """Bundled ``LabelDelta`` with optional link and basal-body session snapshot tokens,
    optional ``relationship_cilium_ids`` for selective restoration (``None`` restores
    full snapshots), and optional ``merge_source`` (``"legacy_filled_merge"`` or
    ``"nucleus_hull_merge"``).
    """

    label_delta: LabelDelta
    link_session_token: LinkSessionSnapshotToken | None = None
    basal_body_session_token: BasalBodySessionSnapshotToken | None = None
    relationship_cilium_ids: frozenset[int] | None = None
    merge_source: str | None = None

    @property
    def nbytes(self) -> int:
        """Bytes in the label delta, excluding relationship records."""
        return self.label_delta.nbytes

    def restore(
        self,
        mask: np.ndarray,
        *,
        state: object | None = None,
    ) -> None:
        """Restore ``mask`` pixels in place, then restore captured link and basal-body
        snapshots (selectively over ``relationship_cilium_ids`` when set, using
        surviving projection and ``cilium_object_masks`` IDs for basal bodies).
        Raises ``ValueError`` if a required registry is absent on ``state``. Pixel
        restoration occurs before that check.
        """
        relationship_cilium_ids = self.relationship_cilium_ids
        self.label_delta.restore(mask)
        live_cilium_ids = None
        if relationship_cilium_ids is not None:
            live_cilium_ids = set(foreground_labels(mask))
            if state is not None:
                live_cilium_ids.update(
                    int(value)
                    for value in getattr(state, "cilium_object_masks", {})
                )
        if self.link_session_token is not None:
            link_registry = getattr(state, "link", None)
            if link_registry is None:
                raise ValueError(
                    "state with LinkRegistry is required to restore this annotation edit"
                )
            if relationship_cilium_ids is None:
                link_registry.restore_session_snapshot(self.link_session_token)
            else:
                link_registry.restore_session_snapshot_for_cilium_ids(
                    self.link_session_token,
                    set(relationship_cilium_ids),
                )
        if self.basal_body_session_token is not None:
            basal_body_registry = getattr(state, "basal_body", None)
            if basal_body_registry is None:
                raise ValueError(
                    "state with BasalBodyRegistry is required to restore this annotation edit"
                )
            if relationship_cilium_ids is None:
                basal_body_registry.restore_session_snapshot(
                    self.basal_body_session_token
                )
            else:
                basal_body_registry.restore_session_snapshot_for_cilium_ids(
                    self.basal_body_session_token,
                    set(relationship_cilium_ids),
                    set(live_cilium_ids or ()),
                )


EditDelta = LabelDelta | AnnotationEditDelta


@dataclass
class EditHistory:
    """Undo stack bounded by ``max_ops`` and an optional ``max_bytes`` budget over
    coordinate and label arrays.
    """
    max_ops: int = 32
    max_bytes: int | None = None
    _stack: deque[EditDelta] = field(default_factory=deque)
    _total_bytes: int = 0

    def push(self, delta: EditDelta) -> bool:
        """Append ``delta`` and evict oldest entries to fit ``max_ops`` and
        ``max_bytes``. Returns ``False`` without evicting earlier entries if
        ``delta.nbytes`` alone exceeds ``max_bytes``.
        """
        if self.max_bytes is not None and delta.nbytes > self.max_bytes:
            # Reject before eviction to preserve earlier undo entries.
            return False
        self._stack.append(delta)
        self._total_bytes += delta.nbytes
        while len(self._stack) > self.max_ops:
            evicted = self._stack.popleft()
            self._total_bytes -= evicted.nbytes
        if self.max_bytes is not None:
            while self._stack and self._total_bytes > self.max_bytes:
                evicted = self._stack.popleft()
                self._total_bytes -= evicted.nbytes
        return True

    def replace_last(self, delta: EditDelta) -> bool:
        """Replace the newest entry (or push onto an empty stack), evicting older
        entries if needed to fit ``max_bytes``. Returns ``False`` without modifying
        the stack if ``delta.nbytes`` alone exceeds ``max_bytes``.
        """
        if not self._stack:
            return self.push(delta)
        if self.max_bytes is not None and delta.nbytes > self.max_bytes:
            return False
        previous = self._stack.pop()
        self._total_bytes -= previous.nbytes
        self._stack.append(delta)
        self._total_bytes += delta.nbytes
        if self.max_bytes is not None:
            while len(self._stack) > 1 and self._total_bytes > self.max_bytes:
                evicted = self._stack.popleft()
                self._total_bytes -= evicted.nbytes
            if self._total_bytes > self.max_bytes:
                evicted = self._stack.pop()
                self._total_bytes -= evicted.nbytes
                return False
        return True

    def undo(
        self,
        mask: np.ndarray,
        *,
        state: object | None = None,
    ) -> None:
        """Restore pixels and any registry snapshots before popping the newest entry. An
        empty stack does nothing. Missing required registries raise ValueError.
        """
        if not self._stack:
            return
        delta = self._stack[-1]
        if isinstance(delta, AnnotationEditDelta):
            delta.restore(
                mask,
                state=state,
            )
        else:
            delta.restore(mask)
        self._stack.pop()
        self._total_bytes -= delta.nbytes

    def discard_last(self) -> None:
        """Drop the newest delta without applying it."""
        if not self._stack:
            return
        delta = self._stack.pop()
        self._total_bytes -= delta.nbytes

    def depth(self) -> int:
        """Number of undo entries retained."""
        return len(self._stack)

    def total_bytes(self) -> int:
        """Sum of retained pixel delta sizes in bytes."""
        return int(self._total_bytes)

    def clear(self) -> None:
        """Forget all retained changes without altering the mask."""
        self._stack.clear()
        self._total_bytes = 0
