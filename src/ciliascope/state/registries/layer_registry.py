"""Primary and nucleus mask references for the open image."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

_VALID_TARGETS = frozenset({"cilium", "nucleus"})


@dataclass(frozen=True)
class LayerSnapshotToken:
    """Captured ``mask_layer`` and ``nucleus_mask_layer`` references for restoration."""

    mask_layer: object | None
    nucleus_mask_layer: object | None


@dataclass(frozen=True)
class LayerStateView:
    """Read-only pair of ``mask_layer`` and ``nucleus_mask_layer`` references."""

    mask_layer: object | None
    nucleus_mask_layer: object | None


@dataclass
class LayerRegistry:
    """Owns the mask-layer reference fields on the annotation state."""

    _mask_layer: object | None = None
    _nucleus_mask_layer: object | None = None

    @property
    def mask_layer(self) -> object | None:
        """Current primary mask reference."""
        return self._mask_layer

    @property
    def nucleus_mask_layer(self) -> object | None:
        """Current dedicated nucleus mask reference."""
        return self._nucleus_mask_layer

    def set_mask_layer(self, layer: object | None) -> None:
        """Set or clear the primary mask layer reference."""
        self._mask_layer = layer

    def set_nucleus_mask_layer(self, layer: object | None) -> None:
        """Set or clear the dedicated nucleus mask layer reference."""
        self._nucleus_mask_layer = layer

    def active_layer_for(self, target: str) -> object | None:
        """Return the layer for ``"cilium"`` or ``"nucleus"``, falling back from
        ``nucleus_mask_layer`` to ``mask_layer`` for nuclei when no dedicated nucleus
        layer exists. Raises ``ValueError`` for unknown targets.
        """
        if target not in _VALID_TARGETS:
            raise ValueError(f"unknown target: {target!r}")
        if target == "cilium":
            return self._mask_layer
        if self._nucleus_mask_layer is not None:
            return self._nucleus_mask_layer
        return self._mask_layer

    def target_for_layer(
        self,
        layer: object,
        *,
        equality_fn: Callable[[object | None, object | None], bool],
    ) -> str:
        """Classify ``layer`` via ``equality_fn`` with nucleus-first precedence: returns
        ``"nucleus"`` if it matches ``nucleus_mask_layer`` or (when
        ``nucleus_mask_layer`` is ``None``) ``mask_layer``, else ``"cilium"``.
        """
        if equality_fn(layer, self._nucleus_mask_layer):
            return "nucleus"
        if self._nucleus_mask_layer is None and equality_fn(layer, self._mask_layer):
            return "nucleus"
        return "cilium"

    def clear_after_cancel(self) -> None:
        """Clear both references after cancellation."""
        self._mask_layer = None
        self._nucleus_mask_layer = None

    def replace_after_inference(self, target: str, layer: object | None) -> None:
        """Replace ``mask_layer`` (``"cilium"``) or ``nucleus_mask_layer``
        (``"nucleus"``) after inference. Raises ``ValueError`` for unknown targets.
        """
        if target not in _VALID_TARGETS:
            raise ValueError(f"unknown target: {target!r}")
        if target == "cilium":
            self._mask_layer = layer
        else:
            self._nucleus_mask_layer = layer

    def forget_if_matches(
        self,
        removed_layer: object,
        *,
        equality_fn: Callable[[object | None, object | None], bool],
    ) -> None:
        """Clear any stored layer reference matching ``removed_layer`` under
        ``equality_fn``.
        """
        if equality_fn(removed_layer, self._mask_layer):
            self._mask_layer = None
        if equality_fn(removed_layer, self._nucleus_mask_layer):
            self._nucleus_mask_layer = None

    def record_snapshot(self) -> LayerSnapshotToken:
        """Capture both layer references without copying layer data."""
        return LayerSnapshotToken(
            mask_layer=self._mask_layer,
            nucleus_mask_layer=self._nucleus_mask_layer,
        )

    def restore_snapshot(self, token: LayerSnapshotToken) -> None:
        """Restore both layer references from a ``LayerSnapshotToken``. Raises
        ``TypeError`` otherwise.
        """
        if not isinstance(token, LayerSnapshotToken):
            raise TypeError(
                f"token must be LayerSnapshotToken, got {type(token).__name__}"
            )
        self._mask_layer = token.mask_layer
        self._nucleus_mask_layer = token.nucleus_mask_layer

    def state_view(self) -> LayerStateView:
        """Return a frozen ``LayerStateView`` of both layer references."""
        return LayerStateView(
            mask_layer=self._mask_layer,
            nucleus_mask_layer=self._nucleus_mask_layer,
        )


__all__ = [
    "LayerRegistry",
    "LayerSnapshotToken",
    "LayerStateView",
]
