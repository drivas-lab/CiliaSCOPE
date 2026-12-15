"""UI helpers for object-backed projection layers."""

from __future__ import annotations

from typing import Any

NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON = "Click a nucleus to edit it."


def active_nucleus_projection_is_read_only(state: Any) -> bool:
    return (
        getattr(state, "active_annotate_target", None) == "nucleus"
        and nucleus_projection_is_read_only(state)
    )


def nucleus_projection_is_read_only(state: Any) -> bool:
    return getattr(state, "object_backed_projection_read_only", False) is True


def mark_nucleus_projection_layer_read_only(layer: Any, *, policy: str | None) -> None:
    metadata = dict(getattr(layer, "metadata", {}) or {})
    metadata["ciliascope_layer_role"] = "nucleus-object-projection"
    if policy is not None:
        metadata["ciliascope_projection_policy"] = policy
    layer.metadata = metadata
    if hasattr(layer, "editable"):
        layer.editable = False
