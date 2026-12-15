"""Per-target configuration for the generic object-overlap subsystem.

Nucleus and cilium overlap differ only in configuration: which Labels layer
holds the integer projection, which object-record dataclass carries a saved
instance, the projection-policy constant, the overlay colour, the banner noun,
the package field, and the per-target object-mask dict on the annotation
state. A :class:`TargetSpec` binds those choices so one controller drives both
targets; a future arbitrary class registers a third spec.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ciliascope.contracts.sample_package import (
    ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    CILIUM_OBJECT_PROJECTION_POLICY,
    NUCLEUS_OBJECT_PROJECTION_POLICY,
    CiliumObject,
    NucleusObject,
)
from ciliascope.data.bbox_mask import BBoxMask

if TYPE_CHECKING:
    from ciliascope.contracts.sample_package import ObjectRecord
    from ciliascope.state.annotation_state import AnnotationState


@dataclass(frozen=True)
class TargetSpec:
    """Per-target bindings the generic overlap controller resolves against."""

    # Canonical target key ("cilium" / "nucleus") the core ObjectStore routes on.
    target: str
    banner_noun: str
    package_field: str
    projection_policy: str
    accepted_review_status: str
    label_layer_accessor: Callable[[AnnotationState], object | None]
    state_masks_accessor: Callable[[AnnotationState], dict[int, BBoxMask]]
    object_record_factory: Callable[..., ObjectRecord]


def _nucleus_label_layer(state: AnnotationState) -> object | None:
    return state.layers.nucleus_mask_layer


def _cilium_label_layer(state: AnnotationState) -> object | None:
    return state.layers.mask_layer


def _nucleus_object_masks(state: AnnotationState) -> dict[int, BBoxMask]:
    return state.nucleus_object_masks


def _cilium_object_masks(state: AnnotationState) -> dict[int, BBoxMask]:
    return state.cilium_object_masks


def _nucleus_record(
    *,
    object_id: int,
    mask_sha256: str,
    review_status: str,
) -> NucleusObject:
    return NucleusObject(
        nucleus_id=object_id,
        mask_sha256=mask_sha256,
        review_status=review_status,
    )


def _cilium_record(
    *,
    object_id: int,
    mask_sha256: str,
    review_status: str,
) -> CiliumObject:
    return CiliumObject(
        cilium_id=object_id,
        mask_sha256=mask_sha256,
        review_status=review_status,
    )


def nucleus_target_spec() -> TargetSpec:
    """Return the nucleus overlap configuration.

    The nucleus projection is built purely from object masks; the shared
    shading is rendered in the nucleus identity colour.
    """

    return TargetSpec(
        target="nucleus",
        banner_noun="nucleus",
        package_field="nucleus_objects",
        projection_policy=NUCLEUS_OBJECT_PROJECTION_POLICY,
        accepted_review_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
        label_layer_accessor=_nucleus_label_layer,
        state_masks_accessor=_nucleus_object_masks,
        object_record_factory=_nucleus_record,
    )


def cilium_target_spec() -> TargetSpec:
    """Return the cilium overlap configuration.

    The cilium projection unions implicit label-only cilia from the primary
    mask; the shared shading is rendered in the cilium identity colour.
    """

    return TargetSpec(
        target="cilium",
        banner_noun="cilium",
        package_field="cilium_objects",
        projection_policy=CILIUM_OBJECT_PROJECTION_POLICY,
        accepted_review_status=ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
        label_layer_accessor=_cilium_label_layer,
        state_masks_accessor=_cilium_object_masks,
        object_record_factory=_cilium_record,
    )
