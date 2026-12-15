"""Task-polymorphic mask schemas and their registry.

A MaskSchema describes how an annotator's integer label mask should be
interpreted: what the foreground classes represent, whether labels are
instance ids or semantic class ids, and which per-task display hints
the annotation widget should apply. Every exported SamplePackage
records one schema id so downstream training and measurement jobs know
what they got.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

_FOREGROUND_KINDS = {"instance", "semantic"}


@dataclass(frozen=True)
class MaskSchema:
    """One task's mask encoding and display conventions."""

    schema_id: str
    foreground_kind: Literal["instance", "semantic"]
    class_names: tuple[str, ...]
    background_index: int
    focus_channel_hint: int | None
    default_brush_size_px: int

    def __post_init__(self) -> None:
        if not isinstance(self.schema_id, str) or not self.schema_id.strip():
            raise ValueError(f"schema_id must be a non-empty string, got {self.schema_id!r}")
        if self.foreground_kind not in _FOREGROUND_KINDS:
            raise ValueError(
                f"foreground_kind must be one of {sorted(_FOREGROUND_KINDS)}, "
                f"got {self.foreground_kind!r}"
            )
        if not isinstance(self.class_names, tuple) or len(self.class_names) == 0:
            raise ValueError(
                f"class_names must be a non-empty tuple of strings, got {self.class_names!r}"
            )
        for name in self.class_names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"class_names entries must be non-empty strings, got {name!r}")
        if not isinstance(self.background_index, int) or self.background_index < 0:
            raise ValueError(
                f"background_index must be a non-negative int, got {self.background_index!r}"
            )
        if self.focus_channel_hint is not None:
            if not isinstance(self.focus_channel_hint, int) or self.focus_channel_hint < 0:
                raise ValueError(
                    "focus_channel_hint must be None or a non-negative int, "
                    f"got {self.focus_channel_hint!r}"
                )
        if not isinstance(self.default_brush_size_px, int) or self.default_brush_size_px <= 0:
            raise ValueError(
                "default_brush_size_px must be a positive int, "
                f"got {self.default_brush_size_px!r}"
            )


_REGISTRY: dict[str, MaskSchema] = {}


def register_mask_schema(schema: MaskSchema) -> None:
    """Register a MaskSchema. Re-registering identical content is a no-op."""
    existing = _REGISTRY.get(schema.schema_id)
    if existing is not None and existing != schema:
        raise ValueError(
            f"mask schema {schema.schema_id!r} is already registered with different content"
        )
    _REGISTRY[schema.schema_id] = schema


def get_mask_schema(schema_id: str) -> MaskSchema:
    """Look up a registered MaskSchema by id."""
    try:
        return _REGISTRY[schema_id]
    except KeyError as err:
        known = sorted(_REGISTRY.keys())
        raise KeyError(
            f"unknown mask schema {schema_id!r}; registered schemas: {known}"
        ) from err


def list_mask_schemas() -> tuple[MaskSchema, ...]:
    """Return every registered MaskSchema in registration order."""
    return tuple(_REGISTRY.values())


CILIUM_INSTANCE = MaskSchema(
    schema_id="cilium-instance",
    foreground_kind="instance",
    class_names=("cilium",),
    background_index=0,
    focus_channel_hint=1,
    default_brush_size_px=2,
)

NUCLEUS_INSTANCE = MaskSchema(
    schema_id="nucleus-instance",
    foreground_kind="instance",
    class_names=("nucleus",),
    background_index=0,
    focus_channel_hint=0,
    default_brush_size_px=8,
)

CILIUM_SEMANTIC_BINARY = MaskSchema(
    schema_id="cilium-semantic-binary",
    foreground_kind="semantic",
    class_names=("cilium",),
    background_index=0,
    focus_channel_hint=1,
    default_brush_size_px=2,
)

NUCLEUS_SEMANTIC_BINARY = MaskSchema(
    schema_id="nucleus-semantic-binary",
    foreground_kind="semantic",
    class_names=("nucleus",),
    background_index=0,
    focus_channel_hint=0,
    default_brush_size_px=8,
)

register_mask_schema(CILIUM_INSTANCE)
register_mask_schema(NUCLEUS_INSTANCE)
register_mask_schema(CILIUM_SEMANTIC_BINARY)
register_mask_schema(NUCLEUS_SEMANTIC_BINARY)
