"""Target-generic controller for passive draw-time overlap annotation.

One controller drives both targets against a :class:`TargetSpec`. The full
per-instance object-mask dict is the carried truth; the integer Labels layer
and the overlap overlay are derived from it on each edit.

This controller is the shell adapter between the annotation state and the
headless projection core: it resolves the target's object-mask dict and Labels
layer off :class:`AnnotationState`, reads and writes the layer array, and
translates the core :class:`ProjectionLiftError` into a target-named refusal.
The overlap numerics it drives -- the lowest-id-wins projection, the
shared-pixel overlap mask, the stroke fold, and the projection-only lift --
live in :mod:`ciliascope.data.object_projection` so they run without a Qt event
loop; the methods here only wire those calls to layers and state. The
edit-capture (:meth:`capture_stroke_overlap`), live-derive
(:meth:`derive_projection_and_overlay`), save (:meth:`save_overlap_records`),
and load-seed (:meth:`seed_object_backing_from_projection`) mechanisms are the
draw-time authoring path the annotate, mask-coordination, and export surfaces
call into.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.nucleus_component_policy import apply_nucleus_component_policy
from ciliascope.data.object_projection import (
    ProjectionLiftError,
    fold_stroke_into_object_masks,
    instance_overlap_mask,
    instances_sharing_overlap,
    project_object_masks_onto_label_image,
)
from ciliascope.hashing import hash_sample_array

if TYPE_CHECKING:
    from collections.abc import Callable

    from ciliascope_napari.shared.overlays.object_overlap.target_spec import TargetSpec
    from ciliascope.state.annotation_state import AnnotationState


class ObjectBackingProjectionError(ValueError):
    """A target's projection-only label cannot be backed by a single object mask.

    The target-named translation of :class:`ProjectionLiftError`: it carries the
    banner noun (``"nucleus"`` / ``"cilium"``) alongside the offending label and
    component count so a boundary can present an actionable refusal -- naming the
    instance and pointing at re-annotation -- while the pure core lift stays free
    of any target or UI vocabulary. This guards genuinely-external malformed
    input (a hand-edited package whose stored projection-only label is two or
    more disconnected blobs and which defeats the package equality guard). The
    annotator's own working copy never raises it: the working-copy restore
    splits a multi-component projection-only label into single-component
    instances before backing them, so its recovery surface is never a dead end.
    """

    def __init__(
        self,
        *,
        banner_noun: str,
        label: int,
        component_count: int,
    ) -> None:
        self.banner_noun = str(banner_noun)
        self.label = int(label)
        self.component_count = int(component_count)
        super().__init__(
            f"{self.banner_noun} projection-only label {self.label} has "
            f"{self.component_count} disconnected components. Re-annotate that "
            "instance under the current single-component model."
        )


@dataclass(frozen=True)
class OverlapSaveResult:
    """Outcome of deriving object records at save time.

    ``written`` lists the ids whose record was created or rewritten this save.
    Every instance stays object-backed: a backed instance that stops
    overlapping keeps its mask and record, so the save drops nothing.
    """

    written: frozenset[int]


class ObjectOverlapController:
    """Drive passive overlap capture and derivation for one target."""

    def __init__(self, spec: TargetSpec) -> None:
        self._spec = spec

    @property
    def spec(self) -> TargetSpec:
        return self._spec

    def object_masks(self, state: AnnotationState) -> dict[int, BBoxMask]:
        """Return this target's per-instance object-mask dict (the carried truth)."""

        return self._spec.state_masks_accessor(state)

    def seed_object_backing_from_projection(
        self,
        state: AnnotationState,
        *,
        review_status_for: Callable[[int], str | None],
    ) -> set[int]:
        """Back every projection label that lacks an object mask.

        Per-object boolean masks are canonical truth, so every instance must be
        object-backed before a package snapshot is written, and the same lift
        is used when a projection-only package is reopened. This reads the
        target's integer Labels layer, lifts each label that has no object mask
        into a single full-canvas :class:`BBoxMask` (the lift leaves
        already-backed ids untouched, since their stored mask may carry overlap
        the projection cannot show), and ensures every backed mask id has a
        matching object record whose review status is ``review_status_for(id)``.
        Existing records are left untouched. The projection layer is read,
        never written.

        ``review_status_for`` supplies the object eligibility state. Returning
        ``None`` preserves a projection-only label without creating object backing.

        Returns the set of ids whose masks were newly lifted from projection.
        """

        layer = self._spec.label_layer_accessor(state)
        if layer is None:
            return set()
        data = np.asarray(getattr(layer, "data", None))
        if data.ndim != 2:
            return set()
        if self._spec.target == "nucleus":
            # No pixel size needed: the policy only separates a fragment from
            # the object it clings to, which is a ratio, so the overlap view
            # stays policed even when the pixel size is unknown. The physical
            # size floor lives in the measurement profile instead.
            policy = apply_nucleus_component_policy(data)
            # De-speckling is welcome here; splitting is not. Giving a second id
            # to a label whose pixels are two whole blobs decides instance
            # identity on the annotator's behalf, and on this path it would do so
            # invisibly, because the split record has no reader. A label the
            # policy would split is therefore refused with the same
            # re-annotation guidance a malformed projection gets, while a label
            # it merely de-speckles is lifted as the one instance it is. Only
            # projection-only labels are judged: a backed label's stored mask is
            # canonical and the lift leaves it alone.
            backed_ids = set(state.object_store.masks_for_target(self._spec.target))
            split = next(
                (
                    record
                    for record in policy.splits
                    if int(record.source_id) not in backed_ids
                ),
                None,
            )
            if split is not None:
                lift_error = ProjectionLiftError(
                    label=int(split.source_id),
                    component_count=len(split.component_sizes),
                    canvas_shape=(int(data.shape[0]), int(data.shape[1])),
                )
                raise self._target_lift_error(lift_error) from lift_error
            data = policy.mask
        try:
            return state.object_store.reconcile_from_projection(
                self._spec.target,
                data,
                record_factory=self._spec.object_record_factory,
                review_status_for=review_status_for,
                hasher=hash_sample_array,
            )
        except ProjectionLiftError as err:
            raise self._target_lift_error(err) from err

    def _target_lift_error(
        self, err: ProjectionLiftError
    ) -> ObjectBackingProjectionError:
        return ObjectBackingProjectionError(
            banner_noun=self._spec.banner_noun,
            label=err.label,
            component_count=err.component_count,
        )

    def derive_overlap_mask(
        self, object_masks: Mapping[int, BBoxMask | np.ndarray]
    ) -> np.ndarray:
        """Return the canvas mask of pixels claimed by two or more instances.

        N-way overlap is included: any pixel claimed by at least two object
        masks is set. An empty input yields a zero-size array.
        """

        return instance_overlap_mask(object_masks)

    def instances_sharing_pixels(
        self, object_masks: Mapping[int, BBoxMask | np.ndarray]
    ) -> set[int]:
        """Return the ids whose mask shares at least one pixel with another.

        An instance participates in an overlap exactly when its mask intersects
        the shared-pixel region. Non-overlapping instances are excluded, so the
        result is the set the banner names and the save path writes records for.
        """

        return instances_sharing_overlap(object_masks)

    def capture_stroke_overlap(
        self,
        state: AnnotationState,
        *,
        pre_stroke: np.ndarray,
        post_stroke: np.ndarray,
        active_id: int,
    ) -> set[int]:
        """Fold a stroke's effect on the object-mask dict for the active target.

        ``active_id`` is the instance the stroke painted or erased;
        ``pre_stroke`` and ``post_stroke`` are the integer label image before
        and after it. A pixel the stroke took from another non-zero instance is
        a same-target collision: the active instance and every displaced
        instance are folded into ``state.{target}_object_masks`` as full
        per-object masks, each carrying the shared pixels, so the lowest-id-wins
        projection and the overlap overlay derive from the dict. The displaced
        instance's full pre-stroke footprint is captured before the integer
        pixels are lost.

        Once the active instance is object-backed its mask is the carried truth
        for its whole footprint, not only the shared region, so the stroke's
        own effect on it is folded too: pixels it gains over background extend
        the mask and pixels it erases shrink it. That keeps the dict in step
        with the integer layer the per-edit derive rebuilds from it, and makes
        overlap reversible -- erasing the shared region empties the overlap.

        Returns the ids whose object mask was written or dropped (the active id
        plus every displaced instance). A stroke whose active instance is a
        plain integer label and overwrote no other instance folds nothing and
        returns the empty set: object masks and records exist only where pixels
        are actually shared.
        """

        return fold_stroke_into_object_masks(
            self.object_masks(state),
            pre_stroke=pre_stroke,
            post_stroke=post_stroke,
            active_id=active_id,
        )

    def derive_projection_and_overlay(
        self,
        state: AnnotationState,
        *,
        active_id: int | None = None,
        window: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        """Re-derive the integer projection from the object masks; return overlap.

        The object-mask dict is the carried truth; this writes the derived
        integer label image back to the target's Labels layer so the layer
        reflects the dict between strokes, and returns the shared-pixel overlap
        mask the overlay renders. The projection is lowest-id-wins among the
        object masks, except the active instance wins within its own footprint
        so its contribution -- including shared pixels -- stays visible on the
        layer and erasable with an active-label stroke. Pixels claimed by no
        object mask (non-overlapping instances and background) are preserved.
        Only object-backed ids are rewritten, restricted to ``window`` (a
        ``(y0, y1, x0, x1)`` half-open bbox) when given, so a stroke does not
        rewrite the whole canvas.

        With no object masks or no layer the layer is left untouched and the
        (possibly empty) overlap mask is returned.
        """

        masks = self.object_masks(state)
        overlap = instance_overlap_mask(masks)
        layer = self._spec.label_layer_accessor(state)
        if layer is None or not masks:
            return overlap
        data = np.asarray(getattr(layer, "data", None))
        if data.ndim != 2:
            return overlap
        out = project_object_masks_onto_label_image(
            masks, data, active_id=active_id, window=window
        )
        if out is not None:
            layer.data = out
        return overlap

    def sync_overlap_records(self, state: AnnotationState) -> OverlapSaveResult:
        """Synchronize object records with the current object-mask dict.

        Every instance whose mask currently shares pixels with another is
        written as an accepted object record. An instance that no longer
        overlaps keeps its mask and record -- its content hash is refreshed if
        the geometry changed -- because every instance stays object-backed:
        de-overlapping never reverts an instance to a plain integer label. The
        one exception is a mask the dict carries with no committed record, which
        is not a real instance and is dropped. Annotator identity is a
        sample-level fact (the package annotator, enforced at export), so the
        per-instance record carries no reviewer field and the save needs none.

        A record whose mask is byte-identical to the stored one and is already
        accepted is left untouched, so a model-seeded accepted object keeps its
        ``model_inference`` provenance when an unrelated stroke re-syncs.

        Returns an :class:`OverlapSaveResult` for the caller to refresh from.
        """

        masks = self.object_masks(state)
        records = getattr(state, self._spec.package_field)
        sharing = self.instances_sharing_pixels(masks)
        # Only ids the object-mask dict carries are managed; an instance the dict
        # does not back is a plain label this save does not touch.
        no_longer_overlapping = set(masks) - sharing

        written: set[int] = set()
        for object_id in sorted(sharing):
            full = masks[object_id].to_full_canvas()
            mask_sha256 = hash_sample_array(full)
            existing = records.get(object_id)
            if existing is not None:
                if existing.mask_sha256 == mask_sha256:
                    # Unchanged geometry keeps its existing provenance and
                    # review state. In particular, export refresh must not
                    # convert explicit non-accepted review state into accepted
                    # truth before the gate can surface it.
                    continue
                if existing.review_status != self._spec.accepted_review_status:
                    records[object_id] = replace(
                        existing,
                        mask_sha256=mask_sha256,
                    )
                    written.add(object_id)
                    continue
            records[object_id] = self._spec.object_record_factory(
                object_id=object_id,
                mask_sha256=mask_sha256,
                review_status=self._spec.accepted_review_status,
            )
            written.add(object_id)

        for object_id in no_longer_overlapping:
            # A backed instance that stops overlapping stays backed: its mask
            # and record are kept, the content hash refreshed if the geometry
            # changed. Every instance is object-backed, so the record is always
            # present; a mask without one is left in place rather than dropped.
            existing = records.get(object_id)
            if existing is None:
                continue
            full = masks[object_id].to_full_canvas()
            mask_sha256 = hash_sample_array(full)
            if existing.mask_sha256 != mask_sha256:
                records[object_id] = replace(
                    existing,
                    mask_sha256=mask_sha256,
                )
                written.add(object_id)

        return OverlapSaveResult(written=frozenset(written))

    def save_overlap_records(self, state: AnnotationState) -> OverlapSaveResult:
        """Derive object records from the mask dict at save time.

        The save path first synchronizes object records with the carried masks,
        then rewrites the integer label layer lowest-id-wins from the final
        masks. The active instance does not win here, unlike the mid-edit
        display, so the projection persisted with the package is deterministic.
        """

        result = self.sync_overlap_records(state)
        # Persist the deterministic lowest-id-wins projection (no active winner).
        self.derive_projection_and_overlay(state, active_id=None)
        return result
