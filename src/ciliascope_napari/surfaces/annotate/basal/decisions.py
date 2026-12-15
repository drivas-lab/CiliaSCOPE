"""Per-cilium basal-body decision orchestration.

Every annotator decision on the Basal bodies surface follows one shape:
capture a workspace-history snapshot, mutate ``state.basal_body`` (and the
cilium's reviewed parent-link base, when one exists), record the snapshot,
refresh the points layer and status text, and announce the change. This
controller owns that orchestration so the section keeps only Qt wiring.

The cross-surface coupling to ``state.link`` (a basal-body point that
becomes a reviewed parent-link base, or a cleared decision that drops the
base coordinates) is reached through injected callables rather than a
direct ``state.link`` dependency, so the basal layer stays unaware of the
linking surface's internals.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ciliascope.contracts.sample_package import BasalBodyAnnotation, ParentLink
from ciliascope_napari.shared.overlays.cilium_mask_identity import cilium_ids_for_state
from ciliascope_napari.surfaces.annotate.basal.history import _BasalBodySnapshot
from ciliascope.linking.basal_suggestion_acceptance import (
    accept_basal_body_suggestions,
)


@dataclass(frozen=True)
class BasalDecisionPorts:
    """Named seams a basal decision needs from the live section."""

    state: Any
    capture_snapshot: Callable[[], _BasalBodySnapshot]
    record_snapshot: Callable[[_BasalBodySnapshot], None]
    refresh_points_layer: Callable[[], None]
    refresh_status: Callable[[], None]
    refresh_controls: Callable[[], None]
    set_status_text: Callable[[str], None]
    emit_annotation_changed: Callable[[], None]
    has_prerequisites: Callable[[], bool]
    selected_cilium_id: Callable[[], int | None]
    annotator_error_message: Callable[[], str | None]
    disable_internal: Callable[..., None]
    set_reviewed_parent_link_base: Callable[..., None]
    clear_parent_link_base: Callable[[int], None]
    parent_links: Callable[[], Mapping[int, ParentLink]]
    apply_package_reopen: Callable[[Iterable[ParentLink]], None]


class BasalDecisionController:
    """Apply annotator basal-body decisions as undoable workspace edits."""

    def __init__(self, ports: BasalDecisionPorts) -> None:
        self._ports = ports

    @property
    def _state(self) -> Any:
        return self._ports.state

    def unassigned_cilium_ids(self) -> tuple[int, ...]:
        """Return cilium ids that carry no basal-body record yet.

        These are exactly the cilia counted as "unassigned" in the open
        queue: present in the mask but absent from
        ``state.basal_body.annotations`` (a suggested/predicted cilium
        already has a record and is not unassigned).
        """
        if self._state.layers.mask_layer is None:
            return ()
        cilium_ids = set(cilium_ids_for_state(self._state))
        covered = set(self._state.basal_body.annotations)
        return tuple(sorted(int(c) for c in (cilium_ids - covered)))

    def commit_placement(self, *, cilium_id: int, row: float, col: float) -> None:
        ports = self._ports
        snapshot = ports.capture_snapshot()
        self._state.basal_body.set_annotation(
            cilium_id,
            BasalBodyAnnotation(
                cilium_id=int(cilium_id),
                status="annotated",
                row_px=float(row),
                col_px=float(col),
                scope="persistent",
            ),
        )
        ports.set_reviewed_parent_link_base(
            cilium_id,
            row=float(row),
            col=float(col),
        )
        ports.record_snapshot(snapshot)
        ports.disable_internal(reason="done")
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()

    def mark_not_visible(self) -> None:
        """Record a not-visible basal-body status for the selected cilium."""
        ports = self._ports
        if not ports.has_prerequisites():
            return
        cilium_id = ports.selected_cilium_id()
        if cilium_id is None:
            ports.set_status_text("Select a cilium first.")
            return
        annotator_error = ports.annotator_error_message()
        if annotator_error is not None:
            ports.set_status_text(annotator_error)
            ports.refresh_controls()
            return
        snapshot = ports.capture_snapshot()
        self._state.basal_body.set_annotation(
            cilium_id,
            BasalBodyAnnotation(
                cilium_id=int(cilium_id),
                status="not_visible",
                row_px=None,
                col_px=None,
                scope="persistent",
            ),
        )
        ports.clear_parent_link_base(cilium_id)
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()

    def mark_all_unassigned_not_visible(self) -> None:
        """Record not-visible for every cilium with no basal-body record.

        A single undo entry covers the whole batch. Cilia that already
        carry a record (annotated, suggested, or already not-visible)
        are left untouched.
        """
        ports = self._ports
        if not ports.has_prerequisites():
            return
        annotator_error = ports.annotator_error_message()
        if annotator_error is not None:
            ports.set_status_text(annotator_error)
            ports.refresh_controls()
            return
        unassigned_ids = self.unassigned_cilium_ids()
        if not unassigned_ids:
            return
        snapshot = ports.capture_snapshot()
        for cilium_id in unassigned_ids:
            self._state.basal_body.set_annotation(
                cilium_id,
                BasalBodyAnnotation(
                    cilium_id=int(cilium_id),
                    status="not_visible",
                    row_px=None,
                    col_px=None,
                    scope="persistent",
                ),
            )
            ports.clear_parent_link_base(cilium_id)
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()

    def clear_selected(self) -> None:
        """Remove any record for the currently selected cilium."""
        ports = self._ports
        if not ports.has_prerequisites():
            return
        cilium_id = ports.selected_cilium_id()
        if cilium_id is None:
            ports.set_status_text("Select a cilium first.")
            return
        if cilium_id not in self._state.basal_body.annotations:
            return
        snapshot = ports.capture_snapshot()
        self._state.basal_body.remove_annotation(cilium_id)
        ports.clear_parent_link_base(cilium_id)
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()

    def accept_selected_suggestion(self) -> None:
        """Convert the selected prediction into a human record."""
        ports = self._ports
        if not ports.has_prerequisites():
            return
        cilium_id = ports.selected_cilium_id()
        if cilium_id is None:
            ports.set_status_text("Select a cilium first.")
            return
        current = self._state.basal_body.annotation_for(cilium_id)
        if current is None or current.status != "predicted":
            ports.set_status_text("This cilium has no suggested point.")
            return
        annotator_error = ports.annotator_error_message()
        if annotator_error is not None:
            ports.set_status_text(annotator_error)
            ports.refresh_controls()
            return
        snapshot = ports.capture_snapshot()
        accepted = accept_basal_body_suggestions(
            basal_body_annotations=self._state.basal_body.annotations,
            parent_links=ports.parent_links(),
            cilium_ids=(cilium_id,),
        )
        if not accepted.accepted:
            ports.set_status_text("This cilium has no suggested point.")
            return
        self._state.basal_body.replace_annotations(accepted.basal_body_annotations)
        ports.apply_package_reopen(accepted.parent_links.values())
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()

    def accept_remaining_suggestions(self) -> None:
        """Convert all valid predicted basal-body points to annotated."""
        ports = self._ports
        if not ports.has_prerequisites():
            ports.set_status_text("Basal-body review is not open on this image.")
            return
        annotator_error = ports.annotator_error_message()
        if annotator_error is not None:
            ports.set_status_text(annotator_error)
            ports.refresh_controls()
            return
        snapshot = ports.capture_snapshot()
        accepted = accept_basal_body_suggestions(
            basal_body_annotations=self._state.basal_body.annotations,
            parent_links=ports.parent_links(),
            cilium_ids=tuple(self._state.basal_body.annotations),
        )
        if accepted.accepted:
            self._state.basal_body.replace_annotations(
                accepted.basal_body_annotations
            )
            ports.apply_package_reopen(accepted.parent_links.values())
            ports.record_snapshot(snapshot)
            ports.refresh_points_layer()
            ports.refresh_status()
            ports.emit_annotation_changed()
        parts = []
        if accepted.accepted:
            parts.append(
                f"Accepted {accepted.accepted} "
                f"suggestion{'s' if accepted.accepted != 1 else ''}"
            )
        if accepted.skipped:
            parts.append(f"skipped {accepted.skipped}" if parts else f"Skipped {accepted.skipped}")
        ports.set_status_text(f"{'; '.join(parts)}." if parts else "No suggestions.")

    def discard_suggestions(self) -> None:
        """Remove every predicted basal-body point, keeping human decisions.

        Drops the machine suggestion tier (``predicted``-status records
        placed by a suggestion run) across every cilium, and preserves
        every human decision: an annotator-placed point and an explicit
        not-visible claim both survive. Records one undo entry and
        announces the change only when a suggestion was actually removed.
        Predicted points never set a reviewed parent-link base, so no
        base coordinate is cleared here.
        """
        ports = self._ports
        has_predicted = any(
            annotation.status == "predicted"
            for annotation in self._state.basal_body.annotations.values()
        )
        if not has_predicted:
            ports.set_status_text("No suggestions.")
            return
        snapshot = ports.capture_snapshot()
        removed = self._state.basal_body.discard_machine_suggestions()
        if not removed:
            return
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.refresh_controls()
        ports.emit_annotation_changed()

    def clear_all_annotations(self) -> None:
        ports = self._ports
        if not self._state.basal_body.annotations:
            return
        snapshot = ports.capture_snapshot()
        cleared_cilium_ids = tuple(self._state.basal_body.annotations)
        self._state.basal_body.clear()
        for cilium_id in cleared_cilium_ids:
            ports.clear_parent_link_base(int(cilium_id))
        ports.record_snapshot(snapshot)
        ports.refresh_points_layer()
        ports.refresh_status()
        ports.emit_annotation_changed()
