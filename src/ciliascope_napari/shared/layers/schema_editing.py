"""Mask-layer editing defaults derived from CiliaSCOPE mask schemas."""

from __future__ import annotations

import numpy as np

from ciliascope.contracts.mask_schemas import get_mask_schema


def apply_schema_editing_defaults(layer, schema_id: str) -> None:
    schema = get_mask_schema(schema_id)
    layer.brush_size = schema.default_brush_size_px
    data = np.asarray(layer.data)
    if schema.foreground_kind == "instance":
        layer.selected_label = max(1, int(np.max(data)) + 1)
