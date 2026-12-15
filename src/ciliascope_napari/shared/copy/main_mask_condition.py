"""What an image's main mask holds, when it does not give each cilium its own label.

Cilia are edited, predicted, given basal bodies and saved for training one
label at a time, so each of those needs a main mask with one label per
cilium. The sentences that refuse them say what the main mask holds instead,
which is what the person can recognise on the canvas.
"""

from __future__ import annotations

from ciliascope.contracts.mask_schemas import (
    CILIUM_SEMANTIC_BINARY,
    NUCLEUS_INSTANCE,
    NUCLEUS_SEMANTIC_BINARY,
)

_HOLDS_NUCLEI = frozenset({NUCLEUS_INSTANCE.schema_id, NUCLEUS_SEMANTIC_BINARY.schema_id})


def main_mask_not_per_cilium(schema_id: str | None) -> str:
    """The words after "its main mask" saying why it has no label per cilium.

    ``holds nuclei`` for a main mask of nuclei (one label per nucleus, or
    binary), ``marks every cilium with one value`` for a binary cilium
    mask, and ``is not one label per cilium`` for any other schema.
    """

    if schema_id in _HOLDS_NUCLEI:
        return "holds nuclei"
    if schema_id == CILIUM_SEMANTIC_BINARY.schema_id:
        return "marks every cilium with one value"
    return "is not one label per cilium"
