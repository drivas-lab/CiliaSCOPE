"""Which auxiliary heads a multi-head nnU-Net cilium run trains, by its selection.

The multi-head trainers build every auxiliary head and save every head's
weights whether or not training put a loss on it, so the checkpoint cannot say
which heads learned anything. The run says it instead: the trainer reads
``CILIASCOPE_AUX_HEADS`` from its environment, refuses to start without one of
the selections below, and the training runner records the environment it
handed the trainer. A model pack's ``auxiliary_heads`` is read from that record
through :data:`SELECTION_SUPERVISED_HEADS`.

The base head of these trainers learns the endpoint-side target from every
base coordinate the exported package carries: a person's basal-body point, a
basal-body point a recipe predicted and the annotator exported, and a parent
link's base coordinate (``ciliascope.training.nnunet.aux_case_resampling``).
That is the attested endpoint-side representation, not the reviewed-only one.
"""

from __future__ import annotations

from collections.abc import Mapping

from ciliascope.contracts.base_target_representation import (
    BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1,
)

#: The trainer environment variable naming the selection.
AUX_HEAD_SELECTION_ENV = "CILIASCOPE_AUX_HEADS"

#: The auxiliary heads each selection puts a loss on. Segmentation always trains.
SELECTION_SUPERVISED_HEADS: Mapping[str, frozenset[str]] = {
    "base": frozenset({"base"}),
    "base_nucleus_distance": frozenset({"base", "nucleus_distance"}),
}

#: The base target the multi-head trainers' base head learns.
AUX_TRAINER_BASE_TARGET_REPRESENTATION = BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1


__all__ = [
    "AUX_HEAD_SELECTION_ENV",
    "AUX_TRAINER_BASE_TARGET_REPRESENTATION",
    "SELECTION_SUPERVISED_HEADS",
]
