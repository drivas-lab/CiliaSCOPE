"""Stable identifiers for the trained models that predict a cilium's base point.

A predicted basal-body record names the rule that produced it in
``BasalBodyAnnotation.source_recipe_id``. The centrosome-channel suggestion
(``pericentrin-centroid-recipe-v2``) is one such rule: it looks at a
pericentrin image. The ids here name rules that look at no centrosome channel
at all: a segmentation network trained with a base head says which end of each
cilium it predicted is the base. A reader of a package has to be able to tell
the two apart, because one is evidence from a stain and the other is a model's
inference from the cilium and nucleus channels alone.

Each id is versioned in its own name. A change to the rule is a new id, so a
package on disk keeps meaning what it meant when it was written.
"""

from __future__ import annotations

NNUNET_AUX_ENDPOINT_SIDE_RECIPE_ID = "nnunet-aux-endpoint-side-v1"
"""The base end of each predicted cilium, chosen by an nnU-Net base head.

The network is an nnU-Net ResEnc segmentation network with a base head trained
on the endpoint-side target: for every cilium with base evidence (a persistent
basal-body point, placed by a person or predicted by a recipe, or a parent
link's base coordinate), the end of its skeleton centreline nearer that
evidence is the positive. At inference the segmentation and the base head
come from the same tiled sliding-window pass, Gaussian-weighted and mirrored
as nnU-Net's predictor does it, with an ensemble's base-head planes combined
before any end is chosen. The cilium mask the network predicts is moved onto
nnU-Net's preprocessed grid, each cilium's centreline is traced there, and
the head's score at each centreline end is its mean over the cilium's own
pixels within one pixel of that end and nearer it than the other end. The
higher-scoring end is the base; a tie goes to the end that comes first in
row-major order. That grid pixel is carried back to the native image and
recorded as the predicted base point. A cilium that vanishes on the grid,
whose centreline cannot be traced, or whose two ends fall on one grid pixel
gets no point.
"""

MODEL_PREDICTED_BASE_RECIPE_IDS: frozenset[str] = frozenset(
    {NNUNET_AUX_ENDPOINT_SIDE_RECIPE_ID}
)
"""Every recipe id whose base point comes from a trained model, not a stain."""


def is_model_predicted_base_recipe(recipe_id: str | None) -> bool:
    """Whether a predicted basal-body record came from a trained model's base head."""

    return recipe_id in MODEL_PREDICTED_BASE_RECIPE_IDS


__all__ = [
    "MODEL_PREDICTED_BASE_RECIPE_IDS",
    "NNUNET_AUX_ENDPOINT_SIDE_RECIPE_ID",
    "is_model_predicted_base_recipe",
]
