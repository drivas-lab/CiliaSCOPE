"""Mask event coordination with three-tier refresh scheduling.

Owns mask-content and mask-paint event handlers, relationship
invalidation, refresh scheduling, and parent-link auto-prediction.
Brush burst performance: the deferred workflow-summary refresh fires
once 200 ms after the last stroke, not on every stroke.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.state.mask_invalidation import (
    plan_cilium_mask_invalidation,
    plan_nucleus_mask_invalidation,
    records_following_masks,
    labels_rewritten_between,
)
from ciliascope.data.labels import foreground_labels
from ciliascope.data.object_projection import fold_stroke_into_object_masks
from ciliascope.hashing import hash_sample_array
from ciliascope.instance_edit.normalize import (
    SplitRecord,
    count_connected_components,
    multi_component_label_ids,
)
from ciliascope.instance_edit.piece_sentences import stroke_not_kept_sentence
from ciliascope.io.package.reader import records_kept_after_split
from ciliascope.linking.parent_assignment import parent_links_after_nucleus_split
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE
from ciliascope.contracts.sample_package import REVIEWED_ASSIGNMENT_SOURCES
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.centerline_history import (
    CenterlineHistory,
    centerlines_after_undo,
    remember_centerlines_dropped,
)


def _union_bbox(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """Return the smallest (y0, y1, x0, x1) half-open bbox covering both."""

    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def _counted(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def records_cleared_by_mask_change(
    target: str, *, parent_links: int, basal_body_marks: int
) -> str | None:
    """The footer line for the records a cilium or nucleus mask change cleared, or ``None``.

    Names each kind of record that was cleared, with its count, and no
    other: an edit that cleared one basal-body mark says that, not that
    parent links were cleared as well.
    """

    cleared = []
    if parent_links:
        cleared.append(_counted(parent_links, "parent link", "parent links"))
    if basal_body_marks:
        cleared.append(_counted(basal_body_marks, "basal-body mark", "basal-body marks"))
    if not cleared:
        return None
    noun = "Cilium" if target == "cilium" else "Nucleus"
    return f"{noun} mask changed; {' and '.join(cleared)} cleared for re-review."


@dataclass(frozen=True)
class SplitRecordChanges:
    """What giving the pieces of a label their own labels changed in the records.

    ``cleared_links`` and ``cleared_basal`` are the cilia whose parent link
    and basal body were cleared because the point they were made at lies on
    a piece that was split away. ``relinked`` maps a cilium to the nucleus
    label its link names after a nucleus was split, and
    ``cleared_links_equally_near`` are the cilia whose link to a split
    nucleus was cleared because two pieces were equally near.
    """

    cleared_links: frozenset[int] = frozenset()
    cleared_basal: frozenset[int] = frozenset()
    relinked: Mapping[int, int] = field(default_factory=dict)
    cleared_links_equally_near: frozenset[int] = frozenset()


def _piece_count(footprint: np.ndarray) -> int:
    """The number of 8-connected pieces of one object's canvas footprint.

    Counted inside the footprint's bounding box: labelling a whole
    2048 x 2048 canvas for one thin object takes about 20 ms, its box
    well under one.
    """

    rows = np.flatnonzero(footprint.any(axis=1))
    if rows.size == 0:
        return 0
    cols = np.flatnonzero(footprint.any(axis=0))
    box = footprint[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return count_connected_components(box, connectivity=8)


def _lexical_path_key(path: str | Path) -> str:
    """Normalize an absolute path lexically without touching the filesystem."""

    return os.path.normcase(os.path.abspath(os.fspath(path)))


class MaskEventCoordinator:
    """Coordinates mask events with refresh scheduling and prediction.

    Three refresh tiers during brush bursts:

    ========== ======== ========================================= ============
    Tier       Interval What refreshes                            Cost
    ========== ======== ========================================= ============
    Immediate  0        Selection overlay, strip, active-id badge O(1)
    Debounced  75 ms    Relationship sections, export gate        O(1)/section
    Deferred   200 ms   Export gate, footer, tool palette         O(1)/section
    ========== ======== ========================================= ============
    """

    # Shows, or with ``None`` takes down, the Masks tab sentence about a
    # stroke that was not kept whole, and the objects it is up for. Until
    # the dock names where the sentence goes, nothing is shown.
    _show_stroke_not_kept: Callable[[str | None], None] | None = None
    _stroke_not_kept_for: frozenset[tuple[str, int]] = frozenset()

    def __init__(
        self,
        *,
        state: AnnotationState,
        linking_section: Any,
        basal_body_section: Any,
        get_export_section: Callable[[], Any],
        tool_palette: Any,
        sample_context_strip: Any,
        refresh_hosted_sections: Callable[[], None] | None = None,
        relationship_timer: Any,
        summary_timer: Any,
        prediction_timer: Any,
        record_brush_edit: Callable,
        capture_brush_snapshot: Callable[[str], None],
        snapshot_brush_object_state: Callable[[str], object] | None = None,
        is_cilium_running: Callable[[], bool],
        set_status: Callable[[str], None],
        update_footer_pixel_size: Callable[..., None] | None = None,
        overlap_derive_timer: Any = None,
        is_shutting_down: Callable[[], bool] | None = None,
        link_run_folds: Callable[[], bool] = lambda: False,
        links_proposed_by_folded_run: Callable[[frozenset[int]], None] = lambda _ids: None,
    ) -> None:
        self._state = state
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._get_export_section = get_export_section
        self._tool_palette = tool_palette
        self._sample_context_strip = sample_context_strip
        self._refresh_hosted_sections = refresh_hosted_sections
        self._relationship_timer = relationship_timer
        self._summary_timer = summary_timer
        self._prediction_timer = prediction_timer
        self._record_brush_edit = record_brush_edit
        self._snapshot_brush_object_state = snapshot_brush_object_state
        self._capture_brush_snapshot = capture_brush_snapshot
        self._is_cilium_running = is_cilium_running
        self._set_status = set_status
        self._update_footer_pixel_size = update_footer_pixel_size

        self.last_exported_sample_id: str | None = None
        self.current_export_revision: int = 0
        self.last_exported_revision: int | None = None
        self.last_exported_package_dir: Path | None = None
        self.last_exported_package_fingerprint: str | None = None
        # Measurement freshness reuses the same mask-mutation revision counter
        # as package freshness: a run records the revision the masks carried
        # when it started, so any later mask edit (which bumps the counter)
        # leaves the recorded revision behind and the measurement reads as
        # absent until the current masks are measured again.
        self.last_measured_sample_id: str | None = None
        self.last_measured_revision: int | None = None
        # The revision resets to zero when a sample reloads, so it can repeat
        # over different masks across a reload; the signature of the masks a run
        # measured is recorded alongside it and read only when the revision
        # already matches, disambiguating that collision without hashing masks
        # on the brush-burst path where the revision has already moved on.
        self.last_measured_mask_signature: str | None = None
        # Package fingerprints are computed at explicit export/load boundaries.
        # Routine UI refreshes trust this owned state and never inspect payloads.
        self._active_package_matches_cached: bool = False
        self._last_parent_link_prediction_signature: str | None = None
        self._cilium_mask_snapshot: np.ndarray | None = None
        # The last answer of ``disconnected_cilium_pieces`` with the label
        # list, object-backed ids and mutation revision it was computed for.
        self._disconnected_cilium_pieces_cache: (
            tuple[tuple[int, ...], frozenset[int], int, tuple[tuple[int, int], ...]] | None
        ) = None
        # The mask of each target as it was when its records were last held
        # to it: the layer, a copy of its data, and its labels.
        self._held_masks: dict[str, tuple[Any, np.ndarray, frozenset[int]]] = {}
        # Centerlines can be restored when Undo restores their mask geometry.
        self._centerline_history = CenterlineHistory()
        self._undo_in_progress = False
        # Whether the records of the last working copy put on the canvas
        # were changed by the rule on arrival, so that the canvas differs
        # from that stored copy.
        self._store_copy_was_corrected = False
        self._edit_is_open: Callable[[], bool] = lambda: False
        self._nucleus_mask_snapshot: np.ndarray | None = None
        self._edit_session_refresh_callback: Callable[[], None] | None = None
        # Passive overlap capture for free-paint paths. A same-target stroke
        # that lands on another instance's pixels is folded into per-object
        # masks rather than refused. The controller implementation is shared;
        # target specs supply the storage and projection bindings.
        self._overlap_controllers = {
            "nucleus": ObjectOverlapController(nucleus_target_spec()),
            "cilium": ObjectOverlapController(cilium_target_spec()),
        }
        # The live integer projection and the overlap overlay are re-derived
        # from the object-mask dict once a paint burst settles, not on every
        # paint event: a single-shot timer coalesces the burst so the layer is
        # not rewritten mid-stroke. The window the derive rewrites accumulates
        # the changed region across the burst.
        self._overlap_derive_timer = overlap_derive_timer
        self._is_shutting_down = is_shutting_down or (lambda: False)
        # Whether the next automatic link run belongs to an applied prediction's
        # undo step (asked once per run).
        self._link_run_folds = link_run_folds
        # Told which cilia's link records a folded run changed.
        self._links_proposed_by_folded_run = links_proposed_by_folded_run
        if overlap_derive_timer is not None:
            overlap_derive_timer.timeout.connect(self._flush_overlap_derive)
        self._pending_overlap_windows: dict[str, tuple[int, int, int, int]] = {}
        self._suppress_overlap_derive: (
            Callable[[], AbstractContextManager[None]] | None
        ) = None
        self._refresh_object_overlay: Callable[[], None] | None = None
        self._refresh_cilium_overlap_overlay: Callable[[], None] | None = None

        self._relationship_timer.timeout.connect(self._flush_relationship_refresh)
        self._summary_timer.timeout.connect(self.refresh_workflow_summary)
        self._prediction_timer.timeout.connect(self.on_parent_link_prediction_timer)

    # -- Mask event handlers -------------------------------------------------

    def snapshot_mask(self, target: str) -> None:
        """Capture a pre-change mask snapshot for bounded invalidation.

        A mask on a layer that was not seen before (an image opened, a
        working copy restored, a layer created) is also kept as the copy the
        records are next held to, so that the first change on that layer is
        compared with the mask as it arrived.
        """

        layer = (
            self._state.layers.nucleus_mask_layer
            if target == "nucleus"
            else self._state.layers.mask_layer
        )
        data = None if layer is None else getattr(layer, "data", None)
        snapshot = None if data is None else np.asarray(data).copy()
        if target == "nucleus":
            self._nucleus_mask_snapshot = snapshot
        else:
            self._cilium_mask_snapshot = snapshot
        held = self._held_masks.get(target)
        if held is None or held[0] is not layer:
            self._keep_copy_of_mask(target, layer, self._layer_mask(layer))

    @staticmethod
    def _affected_ids_from_paint_event(event) -> set[int] | None:
        """Extract affected label IDs directly from a napari paint event.

        napari fires ``events.paint`` before updating ``.data``, so
        the snapshot-based comparison sees no change.  The event value
        carries ``(indices, prior_values, next_values)`` tuples that
        name the exact labels involved.
        """
        value = getattr(event, "value", None)
        if not isinstance(value, list):
            return None
        ids: set[int] = set()
        for atom in value:
            if not isinstance(atom, tuple) or len(atom) != 3:
                return None
            _indices, prior, nxt = atom
            for arr in (prior, nxt):
                try:
                    for v in np.asarray(arr).flat:
                        label = int(v)
                        if label != 0:
                            ids.add(label)
                except (TypeError, ValueError):
                    return None
        return ids

    def _affected_ids_from_snapshot(self, target: str) -> set[int] | None:
        """Compute affected label IDs by comparing snapshot with current mask."""
        if target == "nucleus":
            snapshot = self._nucleus_mask_snapshot
            layer = self._state.layers.nucleus_mask_layer
        else:
            snapshot = self._cilium_mask_snapshot
            layer = self._state.layers.mask_layer
        if snapshot is None or layer is None:
            return None
        current = np.asarray(getattr(layer, "data", None))
        if current is None or current.shape != snapshot.shape:
            return None
        diff_mask = snapshot != current
        if not np.any(diff_mask):
            return set()
        old_labels = set(int(x) for x in np.unique(snapshot[diff_mask]))
        new_labels = set(int(x) for x in np.unique(current[diff_mask]))
        affected = (old_labels | new_labels) - {0}
        return affected

    def on_mask_content_changed(self, _event=None) -> None:
        target = self._primary_mask_target()
        if target != "nucleus" and self._basal_body_section.is_place_mode_active:
            self._basal_body_section.exit_place_mode(reason="mask_replaced")
        if self._is_cilium_running():
            self._basal_body_section.cancel_basal_body_run(discard_results=True)
            return
        if self._layer_is_in_brush_mode(self._state.layers.mask_layer):
            self._record_brush_edit(target, event=_event)
            affected = self._affected_ids_from_snapshot(target)
            if target == "nucleus":
                self._invalidate_nucleus_relationship_records(
                    defer_refresh=True, affected_ids=affected
                )
            else:
                self._invalidate_primary_relationship_records(
                    defer_refresh=True, affected_ids=affected
                )
            return
        affected = self._affected_ids_from_snapshot(target)
        self.snapshot_mask(target)
        self._capture_brush_snapshot(target)
        if target == "nucleus":
            self._invalidate_nucleus_relationship_records(affected_ids=affected)
        else:
            self._invalidate_primary_relationship_records(affected_ids=affected)

    def on_nucleus_mask_content_changed(self, _event=None) -> None:
        if self._layer_is_in_brush_mode(self._state.layers.nucleus_mask_layer):
            self._record_brush_edit("nucleus", event=_event)
            affected = self._affected_ids_from_snapshot("nucleus")
            self._invalidate_nucleus_relationship_records(defer_refresh=True, affected_ids=affected)
            return
        affected = self._affected_ids_from_snapshot("nucleus")
        self.snapshot_mask("nucleus")
        self._capture_brush_snapshot("nucleus")
        self._invalidate_nucleus_relationship_records(affected_ids=affected)

    def on_primary_mask_painted(self, _event=None) -> None:
        target = self._primary_mask_target()
        object_snapshot = self._snapshot_object_state_for_brush_undo(target)
        self._capture_overlap_from_paint(target, _event)
        affected = self._record_stroke_and_name_its_objects(target, _event, object_snapshot)
        if target == "nucleus":
            self._invalidate_nucleus_relationship_records(defer_refresh=True, affected_ids=affected)
        else:
            self._invalidate_primary_relationship_records(defer_refresh=True, affected_ids=affected)

    def on_nucleus_mask_painted(self, _event=None) -> None:
        object_snapshot = self._snapshot_object_state_for_brush_undo("nucleus")
        self._capture_overlap_from_paint("nucleus", _event)
        affected = self._record_stroke_and_name_its_objects(
            "nucleus", _event, object_snapshot
        )
        self._invalidate_nucleus_relationship_records(defer_refresh=True, affected_ids=affected)

    def _record_stroke_and_name_its_objects(
        self, target: str, event: Any, object_snapshot: object | None
    ) -> set[int] | None:
        """Record a stroke as an undo step and return the objects it changed.

        ``None`` means it is not known which objects changed. A stroke of
        which nothing was kept (every object it touched has its own mask
        and all of those masks are as they were) is not recorded: the
        canvas is drawn back from the object masks, so the step would be
        one press of Undo that does nothing.
        """

        named = self._affected_ids_from_paint_event(event)
        affected = self._without_objects_left_as_they_were(target, named, object_snapshot)
        if named and affected == set():
            return affected
        self._record_brush_edit(target, event=event, object_snapshot=object_snapshot)
        if affected is None:
            affected = self._without_objects_left_as_they_were(
                target, self._affected_ids_from_snapshot(target), object_snapshot
            )
        return affected

    def _primary_mask_target(self) -> str:
        schema = self._state.schema
        if schema is not None and schema.schema_id == NUCLEUS_INSTANCE.schema_id:
            return "nucleus"
        return "cilium"

    def disconnected_cilium_pieces(self) -> tuple[tuple[int, int], ...]:
        """The cilium labels on the canvas whose pixels are in disconnected pieces.

        ``(label, piece count)`` for each, by the rule the package reader
        and the mask tools apply: 8-connected pieces, counted by the core.
        A cilium with its own object mask is left out, because another
        cilium drawn across it can hide its middle in the label image while
        its object mask is one piece. Empty when the primary mask is not a
        cilium-instance mask.
        """

        schema = self._state.schema
        if schema is None or schema.schema_id != CILIUM_INSTANCE.schema_id:
            return ()
        data = self._cilium_mask_data()
        if data is None:
            return ()
        # Every mask edit moves the mutation revision and replaces the
        # state's label list with a new tuple, so the same revision, the
        # same tuple and the same object-backed ids mean the pieces were
        # already counted for this mask. The check then costs nothing on
        # the refreshes no edit caused.
        labels = self._state.cilium_label_ids()
        backed = frozenset(int(value) for value in self._state.cilium_object_masks)
        revision = self.current_export_revision
        cached = self._disconnected_cilium_pieces_cache
        if (
            cached is not None
            and cached[0] is labels
            and cached[1] == backed
            and cached[2] == revision
        ):
            return cached[3]
        pieces = multi_component_label_ids(
            data, protected_ids=backed, known_label_ids=labels
        )
        self._disconnected_cilium_pieces_cache = (labels, backed, revision, pieces)
        return pieces

    def hold_records_to_split(
        self, splits_by_target: Mapping[str, tuple[SplitRecord, ...]]
    ) -> SplitRecordChanges:
        """Bring the records of split objects into line with their new masks.

        Called once the masks on the canvas hold the split, whichever way
        it was made: the Split fragments action, a restored working copy,
        an image opened again. The label that kept the largest piece keeps
        its parent link and basal body unless the reader's rule for a split
        (:func:`records_kept_after_split`) drops them; a new label has
        none.

        A link to a split nucleus goes to the piece its cilium is nearest
        by the proximity rule's own distance, and is cleared when two
        pieces are equally near
        (:func:`parent_links_after_nucleus_split`).

        Returns what changed, so the caller can say so.
        """

        relinked: dict[int, int] = {}
        cleared_by_nucleus_split: frozenset[int] = frozenset()

        dropped_links: set[int] = set()
        dropped_basal: set[int] = set()
        cilium = tuple(splits_by_target.get("cilium", ()))
        if cilium:
            sources = {int(record.source_id) for record in cilium}
            mask = self._cilium_mask_data()
            if mask is not None and mask.ndim == 2:
                links = self._state.link.links
                basal = self._state.basal_body.annotations
                kept_links, kept_basal = records_kept_after_split(
                    parent_links=tuple(links.values()),
                    basal_body_annotations=tuple(basal.values()),
                    cilium_polylines=self._state.cilium_polylines,
                    split_source_ids=sources,
                    post_split_mask=mask,
                    pixel_size_um=self._state.pixel_size.value,
                )
                kept_link_ids = {int(link.cilium_id) for link in kept_links}
                kept_basal_ids = {int(record.cilium_id) for record in kept_basal}
                dropped_links = {
                    cilium_id
                    for cilium_id in sources
                    if cilium_id in links and cilium_id not in kept_link_ids
                }
                for cilium_id in sorted(dropped_links):
                    self._state.link.remove_link(cilium_id)
                dropped_basal = {
                    cilium_id
                    for cilium_id in sources
                    if cilium_id in basal and cilium_id not in kept_basal_ids
                }
                if dropped_basal:
                    self._state.basal_body.purge_for_instances(dropped_basal)
            self._state.invalidate_label_cache("cilium")
        nucleus = tuple(splits_by_target.get("nucleus", ()))
        if nucleus:
            self._state.invalidate_label_cache("nucleus")
            cilium_mask = self._cilium_mask_data()
            nucleus_layer = self._state.target_mask_layer("nucleus")
            nucleus_mask = (
                None if nucleus_layer is None else np.asarray(nucleus_layer.data)
            )
            if (
                cilium_mask is not None
                and cilium_mask.ndim == 2
                and nucleus_mask is not None
                and nucleus_mask.shape == cilium_mask.shape
            ):
                rewritten, cleared_by_nucleus_split = parent_links_after_nucleus_split(
                    dict(self._state.link.links),
                    cilium_mask=cilium_mask,
                    nucleus_mask=nucleus_mask,
                    pieces_by_nucleus={
                        int(record.source_id): (
                            int(record.surviving_id),
                            *(int(new_id) for new_id in record.new_ids),
                        )
                        for record in nucleus
                    },
                )
                for cilium_id, link in sorted(rewritten.items()):
                    self._state.link.set_link(cilium_id, link)
                    relinked[cilium_id] = int(link.parent_nucleus_id)
                for cilium_id in sorted(cleared_by_nucleus_split):
                    self._state.link.remove_link(cilium_id)
        if dropped_links or dropped_basal or relinked or cleared_by_nucleus_split:
            self.mark_export_affecting_mutation()
        if dropped_links or relinked or cleared_by_nucleus_split:
            # A link this hold removed or moved can be the one that made
            # another cilium's link to the same nucleus a withdrawn one
            # under one cilium per nucleus; the proximity rule is run again
            # over the links as they now are, so no record keeps saying
            # "Nucleus already has a cilium" of a nucleus that has none.
            # The cilia the split itself touched keep what the hold left
            # them: a link cleared for a person to look at again, or
            # because the cilium is equally near two pieces of its nucleus,
            # stays cleared, and a new piece starts with no link, as the
            # reader's rule for a split has it. The caller's undo step
            # covers the run.
            split_cilia = (
                {int(record.source_id) for record in cilium}
                | {int(new_id) for record in cilium for new_id in record.new_ids}
                | dropped_links
                | set(cleared_by_nucleus_split)
            )
            # Each split cilium ends with the record the hold left it, or none;
            # the rule derives every other cilium's record with them in place.
            self._linking_section.rerun_rule_keeping(split_cilia)
            self._last_parent_link_prediction_signature = (
                self._parent_link_prediction_signature()
            )
        return SplitRecordChanges(
            cleared_links=frozenset(dropped_links),
            cleared_basal=frozenset(dropped_basal),
            relinked=relinked,
            cleared_links_equally_near=cleared_by_nucleus_split,
        )

    def set_edit_open_probe(self, probe: Callable[[], bool]) -> None:
        """Give the coordinator the question "is an edit open on the canvas"."""

        self._edit_is_open = probe

    def hold_records_to_masks(self, *, arrived_from_store: bool = False) -> None:
        """Reconcile centerlines, parent links and basal bodies with the masks.

        Compare completed edits with the last held masks before saving.
        Leave both copies alone during an open edit so Cancel can restore
        the original and Done can detect geometry changes.

        A working copy supplies its own masks and records together. Discard
        the previous field's comparison state and check the restored
        centerlines against their cilia.
        """

        state = self._state
        if arrived_from_store:
            self._held_masks = {}
            self._centerline_history.centerlines_before_change = None
        elif self._edit_is_open():
            return
        # A stored package reads cilium records against the primary mask and
        # nucleus records against the nucleus mask. With a nucleus primary
        # mask, Masks › Save for training records the primary mask's labels
        # under the nucleus target, which that reading does not describe, so
        # nothing is judged.
        if self._primary_mask_target() == "nucleus":
            return
        cilium_mask = self._layer_mask(state.layers.mask_layer)
        cilium_copy_before = self._held_masks.get("cilium")
        changed_cilia, _ = self._labels_changed_since_held(
            "cilium", state.layers.mask_layer, cilium_mask
        )
        cilium_mask_changed = bool(changed_cilia)
        polylines = tuple(state.cilium_polylines)
        undo = self._undo_in_progress
        if not (polylines or state.link.links or state.basal_body.annotations or undo):
            return
        kept = records_following_masks(
            cilium_mask=cilium_mask,
            cilium_mask_changed=cilium_mask_changed,
            cilium_object_ids=state.object_mask_ids("cilium"),
            cilium_polylines=polylines,
            parent_links=state.link.links,
            basal_body_annotations=state.basal_body.annotations,
            check_centerline_geometry=arrived_from_store,
            pixel_size_um=state.pixel_size.value,
        )
        if arrived_from_store and (
            kept.cilium_polylines != polylines
            or kept.cilium_ids_gone
        ):
            self._store_copy_was_corrected = True
        centerlines = kept.cilium_polylines
        if undo:
            if cilium_mask_changed:
                centerlines = centerlines_after_undo(cilium_mask, polylines, self._centerline_history)
        elif polylines and not centerlines and cilium_mask_changed and cilium_copy_before:
            # The set is remembered with the mask it was derived from, so
            # that Undo can give it back when it gives that mask back.
            remember_centerlines_dropped(self._centerline_history, cilium_copy_before[1], polylines)
        if centerlines != polylines:
            state.cilium_polylines = centerlines
        if kept.cilium_ids_gone:
            state.relationships.notify_cilium_ids_disappeared(
                cilium_ids=set(kept.cilium_ids_gone)
            )

    def note_store_copy_corrected(self) -> None:
        """Record that the working copy just put on the canvas arrived with records left out."""

        self._store_copy_was_corrected = True

    def take_store_copy_was_corrected(self) -> bool:
        """Whether the working copy last put on the canvas lost records on arrival; asked once.

        A copy written while a record named an object its mask had lost
        comes back without that record. The canvas then holds something the
        stored copy does not, and the caller saves it again.
        """

        corrected = self._store_copy_was_corrected
        self._store_copy_was_corrected = False
        return corrected

    def take_masks_as_held(self) -> None:
        """Take the masks on the canvas as the ones the records were last held to.

        For a restore that put back masks together with their own records:
        the next time the records are held to the masks, nothing has
        changed, so their geometry records remain valid.
        """

        layers = self._state.layers
        for target, layer in (("cilium", layers.mask_layer), ("nucleus", layers.nucleus_mask_layer)):
            self._keep_copy_of_mask(target, layer, self._layer_mask(layer))

    def begin_undo(self) -> None:
        """Judge what is pending, then treat the next mask change as Undo's."""

        self.hold_records_to_masks()
        self._undo_in_progress = True

    def end_undo(self) -> None:
        try:
            self.hold_records_to_masks()
        finally:
            self._undo_in_progress = False

    def _labels_changed_since_held(
        self, target: str, layer: Any, mask: np.ndarray | None
    ) -> tuple[frozenset[int], frozenset[int]]:
        """Labels whose pixels changed since the kept copy, and those among them that are new.

        A layer with no kept copy, or one of another shape, has nothing to be
        compared with: a copy is kept and nothing is reported.
        """

        held = self._held_masks.get(target)
        if mask is None or held is None or held[0] is not layer:
            self._keep_copy_of_mask(target, layer, mask)
            return frozenset(), frozenset()
        changed = labels_rewritten_between(held[1], mask)
        if changed is None:
            self._keep_copy_of_mask(target, layer, mask)
            return frozenset(), frozenset()
        if not changed:
            return frozenset(), frozenset()
        labels_before = held[2]
        self._keep_copy_of_mask(target, layer, mask)
        return changed, (self._held_masks[target][2] - labels_before)

    def _keep_copy_of_mask(self, target: str, layer: Any, mask: np.ndarray | None) -> None:
        if mask is None:
            self._held_masks.pop(target, None)
            return
        self._held_masks[target] = (layer, mask.copy(), foreground_labels(mask))

    @staticmethod
    def _layer_mask(layer) -> np.ndarray | None:
        data = None if layer is None else getattr(layer, "data", None)
        if data is None:
            return None
        mask = np.asarray(data)
        return None if mask.ndim == 0 else mask

    @staticmethod
    def _layer_is_in_brush_mode(layer) -> bool:
        return layer is not None and getattr(layer, "mode", None) in {
            "paint",
            "erase",
        }

    def _snapshot_object_state_for_brush_undo(self, target: str) -> object | None:
        snapshot = self._snapshot_brush_object_state
        if snapshot is None:
            return None
        return snapshot(target)

    def _capture_overlap_from_paint(self, target: str, event) -> None:
        """Fold a free-paint collision into one target's per-object masks.

        napari fires ``events.paint`` with the changed pixels carried in
        ``(indices, prior, next)`` atoms. The images before and after the
        stroke are rebuilt from them; the controller folds the active and
        any same-target displaced instance into the target's object masks
        and no-ops when no object mask is involved.
        """

        layer = (
            self._state.layers.nucleus_mask_layer
            if target == "nucleus"
            else self._state.layers.mask_layer
        )
        if layer is None:
            return
        atoms = self._paint_event_pixel_atoms(event)
        self._capture_overlap_from_paint_atoms(target, layer, atoms)

    def _capture_overlap_from_paint_atoms(
        self,
        target: str,
        layer: Any,
        atoms: list[tuple[tuple[Any, ...], np.ndarray, np.ndarray]],
    ) -> None:
        """Fold already-parsed paint atoms into the target's object masks.

        The atoms carry each changed pixel's label before and after, so the
        stroke is rebuilt from them and does not depend on whether the
        layer already holds it: napari emits the event of a mouse drag
        after writing the pixels and the event of a single programmatic
        paint before.

        The label being painted is folded as the active instance. Every
        other object-backed instance the stroke erased to background is
        folded too, so an erase shrinks the mask of whatever it passed
        over.
        """

        current = np.asarray(getattr(layer, "data", None))
        if current.ndim != 2:
            return
        if not atoms:
            return
        active = int(getattr(layer, "selected_label", 0) or 0)
        if active == 0:
            return
        controller = self._overlap_controller(target)
        if controller is None:
            return
        metadata = self._paint_atom_metadata(atoms, shape=current.shape)
        if metadata is None:
            # An index form the window path does not recognize (a
            # non-integer axis index, an unexpected arity). The stroke's
            # effect on the object masks must still be captured, so fall
            # back to materializing the full canvases.
            pre = current.copy()
            for indices, prior, _nxt in reversed(atoms):
                pre[indices] = prior
            post = pre.copy()
            for indices, _prior, nxt in atoms:
                post[indices] = nxt
            self._fold_stroke_window(
                target,
                controller,
                pre=pre,
                pre_window=pre,
                post_window=post,
                origin_yx=(0, 0),
                active=active,
                affected_ids=None,
            )
            self._accumulate_overlap_window(target, pre, post)
            self._schedule_overlap_derive()
            return
        atom_bbox, affected_ids = metadata
        if atom_bbox is None:
            self._schedule_overlap_derive()
            return
        y0, y1, x0, x1 = atom_bbox
        local_atoms = [
            (
                (
                    self._localize_paint_axis_index(indices[0], current.shape[0], y0),
                    self._localize_paint_axis_index(indices[1], current.shape[1], x0),
                ),
                prior,
                nxt,
            )
            for indices, prior, nxt in atoms
        ]
        current_window = current[y0:y1, x0:x1]
        pre_window = current_window.copy()
        for local_indices, prior, _nxt in reversed(local_atoms):
            pre_window[local_indices] = prior
        post_window = pre_window.copy()
        for local_indices, _prior, nxt in local_atoms:
            post_window[local_indices] = nxt
        changed = pre_window != post_window
        if not changed.any():
            self._schedule_overlap_derive()
            return
        if np.array_equal(current_window, pre_window):
            pre = current
        else:
            # The layer already holds the stroke; the image before it is the
            # layer with the stroke's window put back.
            pre = current.copy()
            pre[y0:y1, x0:x1] = pre_window
        changed_ys, changed_xs = np.where(changed)
        local_y0 = int(changed_ys.min())
        local_y1 = int(changed_ys.max()) + 1
        local_x0 = int(changed_xs.min())
        local_x1 = int(changed_xs.max()) + 1
        changed_y0 = y0 + local_y0
        changed_x0 = x0 + local_x0
        pre_changed = pre_window[local_y0:local_y1, local_x0:local_x1]
        post_changed = post_window[local_y0:local_y1, local_x0:local_x1]
        self._fold_stroke_window(
            target,
            controller,
            pre=pre,
            pre_window=pre_changed,
            post_window=post_changed,
            origin_yx=(changed_y0, changed_x0),
            active=active,
            affected_ids=affected_ids,
        )
        self._accumulate_overlap_window(
            target,
            pre_changed,
            post_changed,
            origin_yx=(changed_y0, changed_x0),
        )
        self._schedule_overlap_derive()

    def _fold_stroke_window(
        self,
        target: str,
        controller: ObjectOverlapController,
        *,
        pre: np.ndarray,
        pre_window: np.ndarray,
        post_window: np.ndarray,
        origin_yx: tuple[int, int],
        active: int,
        affected_ids: set[int] | None,
    ) -> None:
        """Bring the object masks into line with one stroke.

        ``pre`` is the label image before the stroke and ``pre_window`` /
        ``post_window`` its changed window before and after, at
        ``origin_yx``.

        An object mask is one connected piece, so the fold cannot hold a
        stroke that leaves an object-backed instance in two (a detached
        addition, an erase through its middle). For a cilium whose mask is
        exactly the pixels its label shows and shares none with another
        object, the mask and its record are dropped instead: the cilium
        goes on as the label on the canvas, with every pixel as drawn, and
        the Masks tab says it is in pieces and offers to split it. A
        cilium that shares pixels with another keeps its mask, the stroke
        is folded as far as one piece allows, and the footer says that part
        of it was not kept.
        """

        masks = controller.object_masks(self._state)
        y0, x0 = origin_yx
        y1 = y0 + int(pre_window.shape[0])
        x1 = x0 + int(pre_window.shape[1])
        erased_others = sorted(
            int(instance_id)
            for instance_id in masks
            if int(instance_id) != active
            and bool(((pre_window == instance_id) & (post_window == 0)).any())
        )
        if self._stroke_not_kept_for & {
            (target, int(instance_id)) for instance_id in (active, *erased_others)
        }:
            self._stroke_not_kept_for = frozenset()
            if self._show_stroke_not_kept is not None:
                self._show_stroke_not_kept(None)
        not_kept: list[int] = []
        for instance_id in (active, *erased_others):
            footprint_after: np.ndarray | None = None
            if instance_id in masks:
                footprint_after = pre == instance_id
                footprint_after[y0:y1, x0:x1] = post_window == instance_id
                if (
                    target == "cilium"
                    and _piece_count(footprint_after) > 1
                    and self._cilium_mask_is_only_its_label(
                        instance_id,
                        masks,
                        footprint_before=pre == instance_id,
                        took_from_another=bool(
                            (
                                (post_window == instance_id)
                                & (pre_window != instance_id)
                                & (pre_window != 0)
                            ).any()
                        ),
                    )
                ):
                    masks.pop(instance_id, None)
                    self._state.cilium_objects.pop(instance_id, None)
                    continue
            fold_stroke_into_object_masks(
                masks,
                pre_stroke=pre,
                post_stroke=post_window,
                active_id=instance_id,
                post_origin_yx=origin_yx,
                affected_ids=affected_ids,
            )
            if footprint_after is None:
                continue
            # The fold kept the whole stroke when the mask holds every pixel
            # the label shows after it and none the stroke erased.
            kept = masks.get(instance_id)
            if kept is None:
                if footprint_after.any():
                    not_kept.append(instance_id)
                else:
                    # Erased to nothing: the object is gone, and its record
                    # goes with its mask. A record without a mask cannot be
                    # stored, so leaving it would stop every later save.
                    records = (
                        self._state.nucleus_objects
                        if target == "nucleus"
                        else self._state.cilium_objects
                    )
                    records.pop(instance_id, None)
                continue
            kept_full = kept.to_full_canvas()
            erased = (pre_window == instance_id) & (post_window == 0)
            if not np.array_equal(kept_full & footprint_after, footprint_after) or bool(
                (kept_full[y0:y1, x0:x1] & erased).any()
            ):
                not_kept.append(instance_id)
        if not_kept:
            sharing = [
                instance_id
                for instance_id in not_kept
                if bool(
                    (
                        (post_window == instance_id)
                        & (pre_window != instance_id)
                        & (pre_window != 0)
                    ).any()
                )
                or self._shares_pixels_with_another(instance_id, masks)
            ]
            sentence = stroke_not_kept_sentence(
                target,
                sharing,
                [instance_id for instance_id in not_kept if instance_id not in sharing],
            )
            self._set_status(sentence)
            # The footer line is replaced by the next save within a second;
            # the Masks tab keeps the sentence until it is acknowledged or
            # the same object is drawn on again.
            self._stroke_not_kept_for = frozenset(
                (target, int(instance_id)) for instance_id in not_kept
            )
            if self._show_stroke_not_kept is not None:
                self._show_stroke_not_kept(sentence)

    @staticmethod
    def _shares_pixels_with_another(instance_id: int, masks: Mapping[int, Any]) -> bool:
        """Whether an object's own mask has a pixel in another object's mask."""

        mask = masks.get(instance_id)
        if mask is None:
            return False
        return any(
            int(other_id) != int(instance_id)
            and mask.intersects_bbox(other)
            and bool(mask.pixel_intersection(other).any())
            for other_id, other in masks.items()
        )

    def _without_objects_left_as_they_were(
        self, target: str, affected: set[int] | None, object_snapshot: object | None
    ) -> set[int] | None:
        """Leave out the labels whose own object mask a stroke did not change.

        An object with its own mask is that mask, not the pixels its label
        shows on the canvas. A stroke that was not kept leaves the mask as
        it was and the canvas is drawn back from it, so the object's
        links and basal body remain unchanged.
        """

        before = getattr(object_snapshot, "masks", None)
        controller = self._overlap_controller(target)
        if affected is None or not before or controller is None:
            return affected
        after = controller.object_masks(self._state)
        unchanged = set()
        for instance_id in affected:
            was, now = before.get(instance_id), after.get(instance_id)
            if was is None or now is None:
                continue
            if was is now or (
                was.origin_yx == now.origin_yx
                and was.canvas_shape == now.canvas_shape
                and np.array_equal(was.dense, now.dense)
            ):
                unchanged.add(instance_id)
        return affected - unchanged

    def _cilium_mask_is_only_its_label(
        self,
        cilium_id: int,
        masks: Mapping[int, Any],
        *,
        footprint_before: np.ndarray,
        took_from_another: bool,
    ) -> bool:
        """Whether a cilium's object mask says nothing its label does not.

        True when the mask covered exactly the pixels the label showed
        before the stroke, the stroke took no pixel from another cilium,
        and no other object mask shares a pixel with it. Dropping such a
        mask loses nothing: the label on the canvas is the whole cilium.
        """

        if took_from_another:
            return False
        mask = masks[cilium_id]
        if not np.array_equal(mask.to_full_canvas(), footprint_before):
            return False
        return not any(
            int(other_id) != int(cilium_id)
            and mask.intersects_bbox(other)
            and bool(mask.pixel_intersection(other).any())
            for other_id, other in masks.items()
        )

    def set_stroke_not_kept_notice(
        self, show: Callable[[str | None], None] | None
    ) -> None:
        """Name where the sentence about a stroke that was not kept whole is shown."""

        self._show_stroke_not_kept = show

    def _overlap_controller(self, target: str) -> ObjectOverlapController | None:
        return self._overlap_controllers.get(target)

    def capture_object_overlap_from_mask_delta(
        self,
        *,
        target: str,
        pre_edit: np.ndarray,
        post_edit: np.ndarray,
        active_id: int,
        save_records: bool = False,
    ) -> set[int]:
        """Fold a programmatic mask edit through the target overlap controller."""

        controller = self._overlap_controller(target)
        if controller is None:
            return set()
        touched = controller.capture_stroke_overlap(
            self._state,
            pre_stroke=pre_edit,
            post_stroke=post_edit,
            active_id=active_id,
        )
        if not touched:
            return set()
        if save_records:
            controller.save_overlap_records(self._state)
            refresh = self._refresh_object_overlay
            if refresh is not None:
                refresh()
            refresh_cilium = self._refresh_cilium_overlap_overlay
            if refresh_cilium is not None:
                refresh_cilium()
            return touched
        self._accumulate_overlap_window(target, pre_edit, post_edit)
        self._schedule_overlap_derive()
        return touched

    def set_overlap_derive_callbacks(
        self,
        *,
        suppress_mask_events: Callable[[], AbstractContextManager[None]] | None,
        refresh_object_overlay: Callable[[], None] | None,
        refresh_cilium_overlap_overlay: Callable[[], None] | None = None,
    ) -> None:
        """Wire the dependencies the deferred overlap derive needs.

        ``suppress_mask_events`` brackets the programmatic projection write so
        it is treated as a redraw, not a fresh user edit; ``refresh_object_overlay``
        repaints the nucleus shared-pixel overlay and
        ``refresh_cilium_overlap_overlay`` the cilium one, both from the
        object-mask dicts the free-paint capture accumulated.
        """

        self._suppress_overlap_derive = suppress_mask_events
        self._refresh_object_overlay = refresh_object_overlay
        self._refresh_cilium_overlap_overlay = refresh_cilium_overlap_overlay

    def _accumulate_overlap_window(
        self,
        target: str,
        pre: np.ndarray,
        post: np.ndarray,
        *,
        origin_yx: tuple[int, int] = (0, 0),
    ) -> None:
        """Grow the pending derive window to cover this stroke's changed pixels."""

        changed = np.asarray(pre) != np.asarray(post)
        if not changed.any():
            return
        ys, xs = np.where(changed)
        origin_y, origin_x = (int(value) for value in origin_yx)
        bbox = (
            origin_y + int(ys.min()),
            origin_y + int(ys.max()) + 1,
            origin_x + int(xs.min()),
            origin_x + int(xs.max()) + 1,
        )
        windows = self._pending_overlap_windows
        windows[target] = _union_bbox(windows.get(target), bbox)

    def _schedule_overlap_derive(self) -> None:
        """Coalesce the burst: start the single-shot derive timer if present."""

        timer = self._overlap_derive_timer
        if timer is not None:
            timer.start()

    def _flush_overlap_derive(self) -> None:
        """Re-derive the integer projection and overlay once the burst settles.

        Reads the object-mask dict the capture accumulated, writes the
        lowest-id-wins projection (active instance winning its own footprint)
        back to each target layer within its pending window, and repaints the
        overlap overlay. The layer write is bracketed so it is not re-processed
        as a user edit.

        Skipped during teardown: an interval-0 single-shot timer armed by the
        last paint stroke can fire after the dock has begun closing, and the
        flush writes ``mask_layer.data`` directly, so a post-teardown firing
        would mutate a half-torn widget.
        """

        if self._is_shutting_down():
            return
        pending = dict(self._pending_overlap_windows)
        if not pending:
            return
        self._pending_overlap_windows = {}
        suppress = self._suppress_overlap_derive
        context = suppress() if suppress is not None else None
        if context is not None:
            with context:
                self._derive_pending_overlap_targets(pending)
        else:
            self._derive_pending_overlap_targets(pending)
        refresh = self._refresh_object_overlay
        if refresh is not None:
            refresh()
        refresh_cilium = self._refresh_cilium_overlap_overlay
        if refresh_cilium is not None:
            refresh_cilium()

    def _derive_pending_overlap_targets(
        self,
        pending: dict[str, tuple[int, int, int, int]],
    ) -> None:
        for target, window in pending.items():
            controller = self._overlap_controller(target)
            if controller is None:
                continue
            layer = controller.spec.label_layer_accessor(self._state)
            if layer is None:
                continue
            active = int(getattr(layer, "selected_label", 0) or 0)
            controller.derive_projection_and_overlay(
                self._state, active_id=active, window=window
            )

    @staticmethod
    def _paint_event_pixel_atoms(event):
        """Return a paint event's ``(indices, prior, next)`` atoms, or ``[]``.

        ``indices`` is the per-axis index tuple napari uses to address the
        changed pixels; ``prior``/``next`` are the label values before and
        after. A malformed or empty value yields an empty list.
        """

        value = getattr(event, "value", None)
        if not isinstance(value, list):
            return []
        atoms = []
        for atom in value:
            if not isinstance(atom, tuple) or len(atom) != 3:
                return []
            indices, prior, nxt = atom
            if not isinstance(indices, tuple):
                return []
            atoms.append((indices, np.asarray(prior), np.asarray(nxt)))
        return atoms

    @staticmethod
    def _paint_axis_positions(index: Any, axis_size: int) -> np.ndarray | None:
        """Return the canvas coordinates selected on one napari paint axis."""

        if isinstance(index, slice):
            start, stop, step = index.indices(int(axis_size))
            return np.arange(start, stop, step, dtype=np.int64)
        values = np.asarray(index)
        if not np.issubdtype(values.dtype, np.integer):
            return None
        coords = values.astype(np.int64, copy=True)
        coords[coords < 0] += int(axis_size)
        if bool(((coords < 0) | (coords >= int(axis_size))).any()):
            return None
        return coords

    @classmethod
    def _paint_atom_metadata(
        cls,
        atoms: list[tuple[tuple[Any, ...], np.ndarray, np.ndarray]],
        *,
        shape: tuple[int, int],
    ) -> tuple[tuple[int, int, int, int] | None, set[int]] | None:
        """Return the atom-addressed bbox and non-zero labels named by it."""

        bbox: tuple[int, int, int, int] | None = None
        affected_ids: set[int] = set()
        for indices, prior, nxt in atoms:
            if len(indices) != 2:
                return None
            rows = cls._paint_axis_positions(indices[0], shape[0])
            cols = cls._paint_axis_positions(indices[1], shape[1])
            if rows is None or cols is None:
                return None
            if rows.size == 0 or cols.size == 0:
                continue
            atom_bbox = (
                int(rows.min()),
                int(rows.max()) + 1,
                int(cols.min()),
                int(cols.max()) + 1,
            )
            bbox = _union_bbox(bbox, atom_bbox)
            try:
                affected_ids.update(
                    int(value)
                    for values in (prior, nxt)
                    for value in np.asarray(values).flat
                    if int(value) != 0
                )
            except (TypeError, ValueError):
                return None
        return bbox, affected_ids

    @classmethod
    def _localize_paint_axis_index(
        cls,
        index: Any,
        axis_size: int,
        origin: int,
    ) -> int | slice | np.ndarray:
        """Translate one napari canvas index to a bbox-local index."""

        positions = cls._paint_axis_positions(index, axis_size)
        if positions is None or positions.size == 0:
            raise ValueError("paint atom contains an invalid or empty axis index")
        if isinstance(index, slice):
            step = int(index.indices(int(axis_size))[2])
            local_first = int(positions.flat[0]) - int(origin)
            local_last = int(positions.flat[-1]) - int(origin)
            if step > 0:
                stop = local_last + 1
            else:
                stop = None if local_last == 0 else local_last - 1
            return slice(local_first, stop, step)
        values = np.asarray(index)
        localized = positions - int(origin)
        if values.ndim == 0:
            return int(localized)
        return localized

    # -- Relationship invalidation -------------------------------------------

    def invalidate_cilium_records(self, affected_ids: set[int]) -> int:
        """Clear records that a cilium-mask edit invalidated.

        Splits the affected ids by whether the cilium id still exists
        in the cilium mask. Structural removal (id gone) drops every
        record keyed by that id, preserving the orphan-purge
        invariant. A same-id edit (the id still exists) drops only
        suggestion-tier parent links, predicted basal bodies, and any
        reviewed basal body whose coordinates now sit outside the
        cilium's mask region. Reviewed parent links survive same-id
        edits because the annotator's parent-nucleus decision is not
        invalidated by a mask touch-up; drift detection elsewhere
        surfaces a "Linked, not nearest" cue when the new proximity
        vote disagrees.

        Returns the count of records actually dropped. Callers use
        this to decide whether to surface a status message naming the
        records as cleared; passing only same-id edits with no
        suggestion-tier records returns 0 and the caller can stay
        silent on that surface.
        """

        affected = {int(cid) for cid in affected_ids}
        live_ids = self._live_cilium_label_ids()
        plan = plan_cilium_mask_invalidation(
            affected_ids=affected,
            live_label_ids=live_ids if live_ids is not None else affected,
            basal_body_annotations=self._state.basal_body.annotations,
            cilium_mask=self._cilium_mask_data(),
            cilium_object_masks=self._state.cilium_object_masks,
        )
        before_links = sum(1 for cid in affected if cid in self._state.link.links)
        before_basal = sum(
            1 for cid in affected if cid in self._state.basal_body.annotations
        )
        if plan.cilium_ids_gone:
            self._state.relationships.notify_cilium_ids_disappeared(
                cilium_ids=set(plan.cilium_ids_gone)
            )
        if plan.cilium_ids_alive:
            alive = set(plan.cilium_ids_alive)
            self._state.link.purge_predictions_for_instances(alive)
            self._state.basal_body.purge_predictions_for_instances(alive)
            if plan.basal_body_ids_outside_mask:
                self._state.basal_body.purge_for_instances(
                    set(plan.basal_body_ids_outside_mask)
                )
        after_links = sum(1 for cid in affected if cid in self._state.link.links)
        after_basal = sum(
            1 for cid in affected if cid in self._state.basal_body.annotations
        )
        self._last_cilium_records_cleared = (
            before_links - after_links,
            before_basal - after_basal,
        )
        cleared = (before_links - after_links) + (before_basal - after_basal)
        if cleared:
            self.mark_export_affecting_mutation()
        return cleared

    def _live_cilium_label_ids(self) -> set[int] | None:
        # An id counts as live when it exists in the label raster or in the
        # object masks. The raster is a lossy lowest-id-wins projection, so a
        # cilium fully covered by lower-id neighbours has no pixels of its own
        # while its object mask is still present. Classifying that as a
        # structural removal would drop the annotator's reviewed parent link and
        # basal-body record, which this invalidation reserves for ids that are
        # genuinely gone.
        return self._state.live_instance_ids("cilium")

    def _cilium_mask_data(self) -> np.ndarray | None:
        layer = self._state.layers.mask_layer
        if layer is None:
            return None
        data = np.asarray(getattr(layer, "data", None))
        if data is None or data.ndim < 2:
            return None
        return data

    def invalidate_nucleus_records(self, affected_ids: set[int]) -> int:
        """Clear parent links invalidated by a nucleus-mask edit.

        Splits the affected nucleus ids by whether the nucleus still
        exists in the nucleus mask. Structural removal (id gone from
        the mask) drops every parent link pointing at that nucleus,
        preserving the orphan-purge invariant. A same-id nucleus edit
        drops only machine-predicted parent links pointing at that
        nucleus so the next bootstrap recomputes them from the new
        geometry, while accepted parent-nucleus decisions survive.

        Returns the count of dropped links.
        """

        affected = {int(nid) for nid in affected_ids}
        live_ids = self._live_nucleus_label_ids()
        plan = plan_nucleus_mask_invalidation(
            affected_ids=affected,
            live_label_ids=live_ids if live_ids is not None else affected,
            parent_links=self._state.link.links,
        )
        ids_alive = affected - set(plan.nucleus_ids_gone)
        had_links = bool(plan.parent_link_cilium_ids) or any(
            link.parent_nucleus_id is not None
            and int(link.parent_nucleus_id) in ids_alive
            for link in self._state.link.links.values()
        )
        if not had_links:
            return 0
        before = len(self._state.link.links)
        if plan.nucleus_ids_gone:
            self._state.relationships.notify_nucleus_ids_disappeared(
                set(plan.nucleus_ids_gone)
            )
        if ids_alive:
            self._state.link.purge_predictions_for_parent_nuclei(ids_alive)
        cleared = before - len(self._state.link.links)
        if cleared:
            self.mark_export_affecting_mutation()
        return cleared

    def _live_nucleus_label_ids(self) -> set[int] | None:
        # An id counts as live when it exists in the label raster or in the
        # object masks. The nucleus raster is the same lossy lowest-id-wins
        # projection as the cilium one, so a nucleus fully covered by lower-id
        # neighbours has no pixels of its own while its object mask is still
        # present. Classifying that as a structural removal would drop the
        # annotator's reviewed parent links pointing at it, which this
        # invalidation reserves for nuclei that are genuinely gone.
        return self._state.live_instance_ids("nucleus")

    def invalidate_cilium_mask_edit(self, affected_ids: set[int]) -> None:
        """Apply saved cilium-mask edit invalidation and refresh UI."""
        self._invalidate_primary_relationship_records(affected_ids=affected_ids)

    def invalidate_nucleus_mask_edit(self, affected_ids: set[int]) -> None:
        """Apply saved nucleus-mask edit invalidation and refresh UI."""
        self._invalidate_nucleus_relationship_records(affected_ids=affected_ids)

    def refresh_restored_cilium_mask_edit(self, affected_ids: set[int]) -> None:
        """Refresh UI after undo restores cilium mask and relationships."""
        # Drop the cached prediction signature so the next mask change
        # re-fires the bootstrap from the restored pre-edit state,
        # rather than being suppressed because the signature still
        # matches the post-save geometry that no longer holds.
        self._last_parent_link_prediction_signature = None
        self._state.invalidate_label_cache("cilium")
        self._linking_section.invalidate_centroid_cache("cilium")
        self._basal_body_section.invalidate_overlay_cache()
        self._basal_body_section.cancel_basal_body_run(discard_results=True)
        self.mark_export_affecting_mutation()
        self.refresh_workflow_summary()
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()

    def refresh_restored_nucleus_mask_edit(self, affected_ids: set[int]) -> None:
        """Refresh UI after undo restores nucleus mask and parent links."""
        # See refresh_restored_cilium_mask_edit for the rationale; a
        # nucleus edit's bootstrap output is keyed on the same
        # (cilium, nucleus) geometry, so undo must drop the signature
        # cache on this path too.
        self._last_parent_link_prediction_signature = None
        self._state.invalidate_label_cache("nucleus")
        self._linking_section.invalidate_centroid_cache("nucleus")
        self.mark_export_affecting_mutation()
        self.refresh_workflow_summary()
        self._linking_section.refresh_controls()

    def _invalidate_primary_relationship_records(
        self, *, defer_refresh: bool = False, affected_ids: set[int] | None = None
    ) -> None:
        self._state.invalidate_label_cache("cilium")
        self._linking_section.invalidate_centroid_cache("cilium")
        self._basal_body_section.invalidate_overlay_cache()
        if affected_ids == set():
            if defer_refresh:
                self._summary_timer.start()
            return
        self._basal_body_section.cancel_basal_body_run(discard_results=True)
        if affected_ids is not None:
            self.invalidate_cilium_records(affected_ids)
            links_cleared, basal_cleared = self._last_cilium_records_cleared
        else:
            links_cleared = len(self._state.link.links)
            basal_cleared = len(self._state.basal_body.annotations)
            self._state.link.clear()
            self._state.basal_body.clear()
        sentence = records_cleared_by_mask_change(
            "cilium", parent_links=links_cleared, basal_body_marks=basal_cleared
        )
        if sentence is not None:
            self._set_status(sentence)
        self.mark_export_affecting_mutation()
        if defer_refresh:
            self._relationship_timer.start()
            self._summary_timer.start()
            return
        self.refresh_workflow_summary()
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()

    def _invalidate_nucleus_relationship_records(
        self, *, defer_refresh: bool = False, affected_ids: set[int] | None = None
    ) -> None:
        self._state.invalidate_label_cache("nucleus")
        self._linking_section.invalidate_centroid_cache("nucleus")
        if affected_ids == set():
            if defer_refresh:
                self._summary_timer.start()
            return
        if affected_ids is not None:
            links_cleared = self.invalidate_nucleus_records(affected_ids)
        else:
            links_cleared = len(self._state.link.links)
            self._state.link.clear()
        sentence = records_cleared_by_mask_change(
            "nucleus", parent_links=links_cleared, basal_body_marks=0
        )
        if sentence is not None:
            self._set_status(sentence)
        self.mark_export_affecting_mutation()
        if defer_refresh:
            self._relationship_timer.start()
            self._summary_timer.start()
            return
        self.refresh_workflow_summary()
        self._linking_section.refresh_controls()

    def _flush_relationship_refresh(self) -> None:
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()
        self._get_export_section().refresh_enabled()
        self._capture_brush_snapshot("cilium")
        self._capture_brush_snapshot("nucleus")
        # Auto-bootstrap deliberately does not fire here: the edit-session
        # save callback owns the trigger, so one in-flight session does not
        # thrash the prediction layer once per paint stroke. A prediction
        # schedules it when its masks are applied; reading a stored package
        # or working copy does not run it at all.

    # -- Refresh scheduling --------------------------------------------------

    def notify_annotation_mutated(self, *, defer: bool = False) -> None:
        if defer:
            self._summary_timer.start()
            return
        self.refresh_workflow_summary()

    def reset_package_freshness(self) -> None:
        # Another image is on the canvas: what was kept about the last one's
        # masks and dropped records does not describe it.
        self._held_masks = {}
        self._centerline_history.clear()
        if self._stroke_not_kept_for:
            self._stroke_not_kept_for = frozenset()
            if self._show_stroke_not_kept is not None:
                self._show_stroke_not_kept(None)
        self._cilium_mask_snapshot = None
        self._nucleus_mask_snapshot = None
        self.current_export_revision = 0
        self.last_exported_sample_id = None
        self.last_exported_revision = None
        self.last_exported_package_dir = None
        self.last_exported_package_fingerprint = None
        self._active_package_matches_cached = False
        # A measurement CSV lives outside the package, so a fresh or reloaded
        # sample starts with no in-memory measured state until it is measured
        # again.
        self.last_measured_sample_id = None
        self.last_measured_revision = None
        self.last_measured_mask_signature = None

    def note_measurement_succeeded(
        self,
        sample_id: str | None,
        revision: int,
        mask_signature: str | None,
    ) -> None:
        """Record that ``sample_id``'s masks at ``revision`` were measured.

        The Measure surface captures the sample id, the mask-mutation revision,
        and a signature of the masks when a run starts, and reports them here on
        success. Recording the revision keeps the recorded freshness describing
        the masks the run actually saw rather than whatever the masks became if
        the user kept editing while the worker ran. Recording against the
        captured sample id (and refusing to record when it no longer matches
        the loaded sample) keeps a run that settles after a sample switch from
        marking a different sample measured when no CSV describes it. The
        signature is the
        final guard: the revision resets to zero on reload and so can repeat
        over different masks, and only the recorded mask content distinguishes
        the masks the run measured from a same-revision successor.
        """

        if sample_id != self._state.identity.sample_id:
            return
        self.last_measured_sample_id = sample_id
        self.last_measured_revision = revision
        self.last_measured_mask_signature = mask_signature

    def mark_export_succeeded(
        self,
        sample_id: str | None,
        *,
        package_dir: str | Path | None = None,
        package_fingerprint: str | None = None,
    ) -> None:
        self.last_exported_sample_id = sample_id
        self.last_exported_revision = self.current_export_revision
        self.last_exported_package_dir = None if package_dir is None else Path(package_dir)
        self.last_exported_package_fingerprint = package_fingerprint
        self._active_package_matches_cached = (
            self.last_exported_sample_id is not None
            and self.last_exported_package_dir is not None
            and self.last_exported_package_fingerprint is not None
        )

    def mark_export_affecting_mutation(self) -> None:
        self.current_export_revision += 1
        self.last_exported_revision = None

    def restore_package_freshness(
        self,
        *,
        sample_id: str | None,
        current_revision: int,
        last_revision: int | None,
        package_dir: str | Path | None = None,
        package_fingerprint: str | None = None,
    ) -> None:
        self.last_exported_sample_id = sample_id
        self.current_export_revision = current_revision
        self.last_exported_revision = last_revision
        self.last_exported_package_dir = None if package_dir is None else Path(package_dir)
        self.last_exported_package_fingerprint = package_fingerprint
        self._active_package_matches_cached = bool(
            sample_id is not None
            and self.last_exported_package_dir is not None
            and package_fingerprint is not None
        )
        # Measurement freshness is tracked in memory only and not carried in
        # the saved working state, so a restored sample starts unmeasured until
        # it is measured again.
        self.last_measured_sample_id = None
        self.last_measured_revision = None
        self.last_measured_mask_signature = None

    def reset_prediction_cache(self) -> None:
        self._last_parent_link_prediction_signature = None

    def seed_proximity_signature_for_restored_state(self) -> None:
        """Take the masks and links just read from storage as belonging together.

        The links of a stored package or working copy were derived for its
        masks, so the proximity rule has nothing to do until a mask or the
        object type changes.
        """

        self._last_parent_link_prediction_signature = self._parent_link_prediction_signature()

    def refresh_workflow_summary(self) -> None:
        self._get_export_section().refresh_enabled()
        # The header switcher tracks the active sample id; the footer
        # badge tracks the pixel-size calibration.
        switcher = getattr(self._sample_context_strip, "sample_switcher", None)
        if switcher is not None and self._state.identity.sample_id is not None:
            switcher.set_current_sample(self._state.identity.sample_id)
        if self._update_footer_pixel_size is not None:
            self._update_footer_pixel_size(
                pixel_size_um=self._state.pixel_size.value,
                pixel_size_source=self._state.pixel_size.source,
            )
        if self._refresh_hosted_sections is not None:
            self._refresh_hosted_sections()
        self.refresh_tool_palette_enablement()

    def refresh_tool_palette_enablement(self) -> None:
        self._tool_palette.refresh_enablement()
        if self._edit_session_refresh_callback is not None:
            self._edit_session_refresh_callback()

    def set_edit_session_refresh_callback(self, callback: Callable[[], None] | None) -> None:
        self._edit_session_refresh_callback = callback

    def cilium_ids_in_primary_mask(self) -> set[int]:
        return set(self._state.cilium_label_ids())

    def artifact_coverage_states(self) -> dict[str, str]:
        """Strict per-artifact coverage predicates for the current sample.

        A headless query over live session state. No surface renders or
        calls it; tests use it to assert workflow coverage. Six artifact
        keys (``predict``, ``annotate``, ``links``, ``basal``, ``pkg``,
        ``measurement``) map to three documented states
        (``absent``, ``partial``, ``complete``). ``predict`` is complete
        once a model prediction has produced masks for the sample, and is
        a distinct signal that a prediction ran: it reads the prediction
        registry, not the editable mask. ``annotate`` is complete once any
        editable mask carries pixels, regardless of whether those pixels
        came from a prediction or a hand drawing. Only user-attested
        relationship records count toward ``complete`` on
        ``links``/``basal``: predicted basal records and
        proximity-assigned / model parent links stay ``partial`` until
        reviewed. ``pkg`` describes whether the current sample state has
        been exported since the last export-affecting mutation.
        ``measurement`` is complete once a per-object measurement has been
        run for the current sample and no mask edit has happened since; it
        never reads ``partial``: a measurement either matches the current
        masks or it does not.
        """
        states: dict[str, str] = {}
        sample_loaded = (
            self._state.identity.sample_id is not None or self._state.image_layer is not None
        )
        schema_id = (
            getattr(self._state.schema, "schema_id", None)
            if self._state.schema is not None
            else None
        )
        is_cilium_schema = schema_id == CILIUM_INSTANCE.schema_id

        prediction_ran = (
            self._state.prediction.predicted_cilium_mask is not None
            or self._state.prediction.predicted_nucleus_mask is not None
        )
        if not sample_loaded or not prediction_ran:
            states["predict"] = "absent"
        else:
            states["predict"] = "complete"

        if not sample_loaded:
            states["annotate"] = "absent"
        else:
            # Read both cached id lists (not np.any over the arrays) so the
            # merged annotate state reflects either editable mask carrying pixels.
            has_cilium_pixels = bool(self._state.cilium_label_ids())
            has_nucleus_pixels = bool(self._state.nucleus_label_ids())
            states["annotate"] = (
                "complete" if has_cilium_pixels or has_nucleus_pixels else "partial"
            )

        cilium_ids = self.cilium_ids_in_primary_mask()

        if not sample_loaded or not is_cilium_schema or not cilium_ids:
            states["links"] = "absent"
        else:
            user_attested = {
                cid
                for cid, link in self._state.link.links.items()
                if getattr(link, "assignment_source", None) in REVIEWED_ASSIGNMENT_SOURCES
            }
            states["links"] = "complete" if user_attested == cilium_ids else "partial"

        if not sample_loaded or not is_cilium_schema or not cilium_ids:
            states["basal"] = "absent"
        else:
            user_attested = {
                cid
                for cid, ann in self._state.basal_body.annotations.items()
                if getattr(ann, "status", None) in {"annotated", "not_visible"}
            }
            states["basal"] = "complete" if user_attested == cilium_ids else "partial"

        if not sample_loaded:
            states["pkg"] = "absent"
        elif self.package_freshness_matches_active_package():
            states["pkg"] = "complete"
        else:
            states["pkg"] = "partial"

        measured_current_masks = (
            sample_loaded
            and self.last_measured_revision is not None
            and self.last_measured_sample_id == self._state.identity.sample_id
            and self.last_measured_revision == self.current_export_revision
            and self.last_measured_mask_signature is not None
            and self.last_measured_mask_signature
            == self.current_measurement_mask_signature()
        )
        states["measurement"] = "complete" if measured_current_masks else "absent"

        return states

    def current_measurement_mask_signature(self) -> str | None:
        """Content signature of the masks a measurement run would measure now.

        The Measure surface captures this when a run starts and records it with
        the run; ``artifact_coverage_states`` compares it here so
        ``measurement`` reads complete only when the masks on screen are the
        ones the recorded run measured. It reads the mask bytes directly, so it
        cannot collide the way the mask-mutation revision can when a reload
        resets the counter to zero over different masks. It is evaluated only
        after the revision and sample already match, keeping it off the
        brush-burst path where the revision has moved.
        """

        cilium = self._label_array_for_prediction(self._state.layers.mask_layer)
        nucleus = self._label_array_for_prediction(
            self._state.layers.nucleus_mask_layer
        )
        if cilium is None and nucleus is None:
            return None
        digest = hashlib.sha256()
        digest.update(b"measurement-mask-signature\0")
        digest.update(str(self._state.identity.sample_id or "").encode("utf-8"))
        digest.update(b"\0")
        if cilium is not None:
            self._update_array_signature(digest, name="cilium", array=cilium)
        if nucleus is not None:
            self._update_array_signature(digest, name="nucleus", array=nucleus)
        return digest.hexdigest()

    def package_freshness_matches_active_package(self) -> bool:
        return (
            self.last_exported_revision == self.current_export_revision
            and self.active_package_matches_last_export()
        )

    def package_is_known_stale(self) -> bool:
        return (
            self.last_exported_revision != self.current_export_revision
            and self.active_package_matches_last_export()
        )

    def active_package_matches_last_export(self) -> bool:
        if (
            self.last_exported_sample_id is None
            or self.last_exported_sample_id != self._state.identity.sample_id
            or self.last_exported_package_dir is None
            or self.last_exported_package_fingerprint is None
        ):
            return False
        active_dir = self._get_export_section().current_target_package_dir_without_io()
        return bool(
            self._active_package_matches_cached
            and active_dir is not None
            and _lexical_path_key(self.last_exported_package_dir)
            == _lexical_path_key(active_dir)
        )

    # -- Parent-link prediction ----------------------------------------------

    def schedule_parent_link_prediction(self) -> None:
        self._prediction_timer.start(0)

    def on_parent_link_prediction_timer(self) -> None:
        if self._is_cilium_running():
            self._prediction_timer.start(25)
            return
        self.maybe_auto_bootstrap_parent_links()

    def maybe_auto_bootstrap_parent_links(
        self, *, record_history: bool = True
    ) -> bool:
        # The link run an applied prediction causes is part of the
        # prediction's own undo step, which gives back the links from before
        # it; it records no step of its own. The answer is read on every
        # call, including one that links nothing, so it never outlives the
        # run that followed the prediction.
        folds_into_prediction = self._link_run_folds()
        links_before = dict(self._state.link.links)
        changed = False
        try:
            signature = self._parent_link_prediction_signature()
            if signature is None:
                return False
            if signature == self._last_parent_link_prediction_signature:
                return False
            # Only cilia without a link record get one; the records of objects
            # the edit or prediction did not touch stay as they are.
            changed = self._linking_section.bootstrap_predicted_parent_links(
                record_history=record_history and not folds_into_prediction
            )
            self._last_parent_link_prediction_signature = signature
            return changed
        finally:
            if folds_into_prediction:
                links_after = self._state.link.links
                self._links_proposed_by_folded_run(
                    frozenset(
                        int(cilium_id)
                        for cilium_id in set(links_before) | set(links_after)
                        if links_before.get(cilium_id) != links_after.get(cilium_id)
                    )
                )

    def _parent_link_prediction_signature(self) -> str | None:
        cilium = self._label_array_for_prediction(self._state.layers.mask_layer)
        nucleus = self._label_array_for_prediction(self._state.layers.nucleus_mask_layer)
        if cilium is None or nucleus is None:
            return None
        digest = hashlib.sha256()
        # The recipe id names the cardinality rule, so after the object type
        # is switched between solitary and multiciliated the next automatic
        # run links cilia that have no record under the declared type.
        # Existing suggestions keep the type they were made under until the
        # user asks for them to be predicted again.
        digest.update(self._linking_section.proximity_recipe_id().encode("ascii"))
        digest.update(b"\0")
        # The fingerprint reads the immutable as-loaded identity
        # record on purpose: the working channels view
        # (channel_layer_paths) may shrink under Skip, but the
        # parent-link prediction signature must stay stable across
        # any per-session UI mutations of the channel set.
        digest.update(str(self._state.identity.sample_id or "").encode("utf-8"))
        digest.update(b"\0")
        for path in self._state.identity.source_paths or ():
            digest.update(str(path).encode("utf-8"))
            digest.update(b"\0")
        self._update_array_signature(digest, name="cilium", array=cilium)
        self._update_array_signature(digest, name="nucleus", array=nucleus)
        return digest.hexdigest()

    @staticmethod
    def _label_array_for_prediction(layer) -> np.ndarray | None:
        if layer is None:
            return None
        data = np.asarray(layer.data)
        if data.ndim != 2:
            return None
        if not np.any(data != 0):
            return None
        return np.ascontiguousarray(data)

    @staticmethod
    def _update_array_signature(
        digest: Any,
        *,
        name: str,
        array: np.ndarray,
    ) -> None:
        digest.update(f"{name}\0{hash_sample_array(array)}\0".encode("ascii"))
