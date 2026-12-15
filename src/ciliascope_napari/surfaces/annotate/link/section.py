"""Parent-nucleus linking section for the annotation dock widget.

The linking tool binds to the cilium and nucleus instance Labels layers
in a sample and captures a per-cilium parent-nucleus assignment through
two opposite-side clicks:

1. Click a cilium or nucleus instance -> the section holds that instance
   as the pending anchor.
2. Click an instance on the opposite mask -> the section records a
   ParentLink from cilium id to parent-nucleus id through the state's
   link registry with full provenance (annotator, timestamp, and
   persistent truth scope).
3. Click Mark orphan -> the section records a ParentLink whose
   parent_nucleus_id is ``None``, meaning the annotator positively
   marked the cilium as having no in-frame parent nucleus.
4. Click empty background on the nucleus layer after step 1 -> the
   section clears any previously recorded link for that cilium.
5. Click empty background on the cilium layer after step 1 -> the
   section cancels the pending selection without touching existing
   links.

Active links render as a Vectors layer from the currently selected
cilium-base estimator to the parent nucleus centroid so the annotator sees
at a glance which cilia are linked. Reviewed manual links require real
annotator identity on the package; automatic proximity suggestions persist
separately as ``assignment_source="proximity_predicted"`` with a recipe id
until an annotator confirms, edits, or marks the cilium orphan.
"""

from __future__ import annotations
import hashlib

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QGroupBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.knowledge.channels.input_bindings import NUCLEUS_RUNNER_BINDING
from ciliascope.contracts.parent_assignment_recipes import proximity_recipe_id
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    REVIEWED_ASSIGNMENT_SOURCES,
    ParentLink,
    is_accepted_parent_link,
    is_explicit_parent_absence,
    is_human_reviewed_parent_link,
)
from ciliascope.data.object_projection import object_ids_covering_point
from ciliascope.io.calibration.pixel_size_conversions import micrometers_to_pixels
from ciliascope.data.label_geometry import (
    bbox_mask_centroids,
    label_centroids,
)
from ciliascope.linking.parent_assignment import (
    DEFAULT_MAX_PARENT_LINK_DISTANCE_UM,
    ProximityAssignmentDiagnostic,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
)
from ciliascope_napari.shared.layers.layer_helpers import (
    connect_viewer_layer_removed,
    layer_removal_cancelled_by_widget,
    sample_layer_retirement_active_for_viewer,
)
from ciliascope_napari.shared.ports.inference_kinds import get_inference_kind
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_active_layer,
    set_layer_mode,
    set_selected_label,
)
from ciliascope_napari.shared.layers.mask_events import MaskLayerEventSubscription
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays.mask_layer_styling import cilium_display_marker
from ciliascope_napari.shared.overlays.cilium_mask_identity import (
    cilium_anchor_for_state,
    cilium_ids_for_state,
)
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    ViewerLayerController,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.surfaces.annotate.link.bootstrap import (
    LinkBootstrapController,
    LinkBootstrapPorts,
)
from ciliascope_napari.surfaces.annotate.link.bulk_assignment import (
    LinkBulkAssignmentController,
)
from ciliascope_napari.surfaces.annotate.link.canvas_bindings import LinkCanvasBindingController
from ciliascope_napari.surfaces.annotate.link.control_state import (
    LinkControlInputs,
    link_controls_presentation_for,
)
from ciliascope.linking.suggestion_acceptance import (
    acceptable_parent_link_suggestion_ids,
)
from ciliascope_napari.surfaces.annotate.link.history import LinkHistory, nucleus_ids_for_state
from ciliascope_napari.surfaces.annotate.link.inference_kinds.base_endpoint import (
    CILIUM_BASE_ENDPOINT_KIND_ID,
)
from ciliascope_napari.surfaces.annotate.link.inference_kinds.base_endpoint import (
    ensure_registered as _ensure_base_endpoint_registered,
)
from ciliascope_napari.surfaces.annotate.link.manual_assignment import (
    LinkManualAssignmentController,
)
from ciliascope_napari.surfaces.annotate.link.proximity import (
    LinkProximityController,
    LinkProximityPorts,
)
from ciliascope_napari.surfaces.annotate.link.review_id_overlay import (
    REVIEW_ID_OVERLAY_LAYER_NAMES,
    LinkReviewIdOverlayController,
)
from ciliascope_napari.surfaces.annotate.link.review_id_state import (
    LinkReviewIdOverlayProvider,
    handle_in_words,
)
from ciliascope_napari.surfaces.annotate.link.review_id_state import (
    _parent_review_display_labels as _parent_review_display_labels,
)
from ciliascope_napari.surfaces.annotate.link.review_queue import LinkReviewQueueController
from ciliascope_napari.surfaces.annotate.link.review_state import (
    LinkReviewRowProvider,
    LinkReviewTally,
    display_link_review_state,
    link_parent_absence_text,
    link_parent_display,
    link_review_title_note,
    open_parent_decision_cilium_ids,
    present_link_current_selection_row,
    present_link_review_status_labels,
    present_rule_difference_notice,
    tally_link_review_rows,
)
from ciliascope_napari.surfaces.annotate.link.vector_overlay import (
    VECTOR_OVERLAY_LAYER_NAMES,
    LinkVectorOverlayController,
)
from ciliascope_napari.surfaces.annotate.link.widgets import (
    LinkDisplayGroup,
    LinkManualReviewGroup,
    LinkResetGroup,
    LinkReviewQueueAdapter,
    LinkReviewQueueGroup,
    LinkReviewStatusGroup,
    LinkSuggestionControlsGroup,
)
from ciliascope.preferences.annotator_copy import (
    annotator_identity_instruction,
    annotator_identity_problem,
)
from ciliascope_napari.shared.review.control_state import WidgetControlState

_ALLOWED_SCOPES = ("persistent",)
_DEFAULT_MAX_LINK_DISTANCE_UM = DEFAULT_MAX_PARENT_LINK_DISTANCE_UM

_LINK_REVIEW_FILTERS = ("unreviewed", "suggested", "all")


def _apply_control_state(control, state: WidgetControlState) -> None:
    """Set a control's enabled state, visibility and tooltip from ``state``.

    ``visible=None`` means the policy does not govern the control's
    visibility, so it is left alone.
    """

    control.setEnabled(state.enabled)
    if state.visible is not None:
        control.setVisible(bool(state.visible))
    control.setToolTip(state.tooltip)


def _mask_digest(data) -> tuple[object, ...]:
    """Shape, dtype and a digest of the bytes of a label image.

    Used only to tell whether a mask is the same as when a proximity vote
    was taken, not for security, so SHA-1 (the fastest digest hashlib
    offers here, about 7 ms for a 2048 x 2048 uint16 image) is enough.
    """

    array = np.ascontiguousarray(np.asarray(data))
    return (
        array.shape,
        str(array.dtype),
        hashlib.sha1(memoryview(array).cast("B")).digest(),
    )


class LinkingSection(QWidget):
    """Two-click parent-nucleus linking over the cilium and nucleus layers."""

    link_changed = Signal()
    automatic_link_changed = Signal()
    user_link_changed = Signal()
    edit_recorded = Signal()
    selection_changed = Signal()
    # Emitted whenever the parent-review interaction toggles between
    # active and inactive. The Annotate widget connects this to the
    # canvas ownership handler that hands the link-review owner the
    # active interaction slot.
    review_enabled_changed = Signal(bool)
    predict_requested = Signal()
    # The review counts in the short form the folded group title shows;
    # the dock puts it on the Parent links title.
    review_title_note_changed = Signal(str)

    @property
    def _cilium_callback(self):
        return self._canvas_bindings.cilium_callback

    @_cilium_callback.setter
    def _cilium_callback(self, value) -> None:
        self._canvas_bindings.cilium_callback = value

    @property
    def _nucleus_callback(self):
        return self._canvas_bindings.nucleus_callback

    @_nucleus_callback.setter
    def _nucleus_callback(self, value) -> None:
        self._canvas_bindings.nucleus_callback = value

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        get_annotator: Callable[[], str],
        theme_broker,
        allow_multiple_cilia_per_nucleus: Callable[[], bool] | None = None,
        load_preferences: Callable[[], UserPreferences],
        clock: Callable[[], str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.viewer_layer_controller: ViewerLayerController | None = None
        self.state = state
        self._theme_broker = theme_broker
        self._get_annotator = get_annotator
        self._load_preferences = load_preferences
        self._allow_multiple_cilia_per_nucleus = (
            allow_multiple_cilia_per_nucleus
            or (
                lambda: self._load_preferences().allow_multiple_cilia_per_nucleus
            )
        )
        # Parent links have no individual timestamp.
        self._clock = clock
        _ensure_base_endpoint_registered()
        self._base_endpoint_kind = get_inference_kind(CILIUM_BASE_ENDPOINT_KIND_ID)
        self._scope = "persistent"
        self._base_endpoint_estimator_id = "centroid"
        self._enabled = False
        # Tracks whether ``set_review_enabled(True)`` can switch the
        # interaction on. False when layer prerequisites are missing
        # and the interaction is not already active. Refreshed inside
        # ``_refresh_controls``.
        self._review_enable_allowed = False
        self._link_tab_active = True
        # The count shown above the repredict action costs one proximity
        # vote over the image, so it is taken again only after the masks,
        # the links, the distance cap or the object type changed.
        self._rule_difference_count = 0
        self._rule_difference_key: tuple[object, ...] | None = None
        self._rule_difference_masks_changed = True
        self.vectors_layer = None
        self.suggestion_vectors_layer = None
        self.suggestion_vector_dash_layer = None
        self.review_halo_layer = None
        self.id_overlay_layer = None
        self.id_text_outline_layer = None
        self.id_text_layer = None
        self.id_hatch_layer = None
        self._id_overlay_removal_layer = None
        self._id_overlay_source_layers = (None, None)
        self._link_review_filter = "unreviewed"
        # Reviewed parent-links whose currently-stored parent disagrees
        # with the latest proximity vote. The set is refreshed at every
        # bootstrap and pruned for cilium ids that have vanished from
        # the mask; per-link mutations (annotator click, clear) drop
        # the affected id so the row immediately stops rendering as
        # outdated.
        self._drifted_reviewed_cilium_ids: set[int] = set()
        # The last proximity vote and what it was taken on; see
        # ``_proximity_diagnostics_for_current_nuclei``.
        self._proximity_vote_cache: tuple[tuple[object, ...], dict] | None = None
        # Cilia whose machine suggestion names a nucleus beyond the distance
        # limit in force, as of the last status refresh; shown as needing
        # review rather than auto-linked.
        self._machine_links_beyond_limit: frozenset[int] = frozenset()
        # Cilia whose withdrawn parent the rule would no longer withdraw, as
        # of the last status refresh: read from storage with the nucleus
        # since freed. Their row says so instead of the withdrawal reason.
        self._freed_withdrawn_parents: frozenset[int] = frozenset()
        self._history = LinkHistory(
            drifted_reviewed_ids=self._drifted_reviewed_cilium_ids,
        )
        self._proximity_controller = LinkProximityController(
            LinkProximityPorts(
                state=self.state,
                drifted_reviewed_ids=self._drifted_reviewed_cilium_ids,
                has_layer_prerequisites=self._has_layer_prerequisites,
                cilium_ids=self._cilium_ids,
                max_distance_px=self._max_link_distance_px,
                set_status_text=lambda text: self.status_label.setText(text),
                assignments_provider=(
                    lambda: self._proximity_assignments_for_current_nuclei()
                ),
            )
        )
        self._bootstrap_controller = LinkBootstrapController(
            LinkBootstrapPorts(
                state=self.state,
                history=self._history,
                proximity=self._proximity_controller,
                has_layer_prerequisites=self._has_layer_prerequisites,
                max_distance_px=self._max_link_distance_px,
                refresh_vectors=self._refresh_vectors,
                refresh_status=self._refresh_status,
                refresh_controls=self._refresh_controls,
                emit_edit_recorded=self.edit_recorded.emit,
                emit_link_changed=self._emit_automatic_link_changed,
                allow_multiple_cilia_per_nucleus=(
                    self._allow_multiple_cilia_per_nucleus
                ),
                diagnostics_provider=(
                    lambda: self._proximity_diagnostics_for_current_nuclei()
                ),
            )
        )
        self._manual_assignment = LinkManualAssignmentController(
            state=self.state,
            history=self._history,
            drifted_reviewed_ids=self._drifted_reviewed_cilium_ids,
            enabled_getter=lambda: self._enabled,
            label_at_cilium=(
                lambda row, col: self._label_at(self.state.layers.mask_layer, row, col)
            ),
            label_at_nucleus=lambda row, col: self._nucleus_id_at(
                row=row,
                col=col,
            ),
            base_coordinate_kwargs=self._base_coordinate_kwargs,
            annotator_error_message=(
                lambda action: self._annotator_error_message(action=action)
            ),
            orphan_target_cilium_id=self._orphan_target_cilium_id,
            mask_layer_available=lambda: self._viewer_has_layer(
                self.state.layers.mask_layer,
            ),
            select_cilium_for_review=(
                lambda cilium_id, seed_yx: self._select_cilium_for_link_review(
                    cilium_id,
                    seed_yx=seed_yx,
                )
            ),
            select_nucleus_for_review=(
                lambda nucleus_id, seed_yx: self._select_nucleus_for_link_review(
                    nucleus_id,
                    seed_yx=seed_yx,
                )
            ),
            clear_link_selection=self._clear_link_selection,
            activate_mask_layer=lambda: self._activate_layer(self.state.layers.mask_layer),
            activate_nucleus_layer=lambda: self._activate_layer(
                self.state.layers.nucleus_mask_layer,
            ),
            refresh_status=self._refresh_status,
            refresh_controls=self._refresh_controls,
            refresh_vectors=self._refresh_vectors,
            set_status_text=lambda text: self.status_label.setText(text),
            emit_link_changed=self._emit_user_link_changed,
            emit_selection_changed=self.selection_changed.emit,
            emit_edit_recorded=self.edit_recorded.emit,
            scope_getter=lambda: self._scope,
            allow_multiple_cilia_per_nucleus=self._allow_multiple_cilia_per_nucleus,
            derive_link_records_for=self._bootstrap_controller.derive_records_for,
            rederive_machine_records=(
                self._bootstrap_controller.rederive_machine_records
            ),
        )
        self._bulk_assignment = LinkBulkAssignmentController(
            state=self.state,
            history=self._history,
            drifted_reviewed_ids_getter=lambda: self._drifted_reviewed_cilium_ids,
            scope_getter=lambda: self._scope,
            base_coordinate_kwargs=self._base_coordinate_kwargs,
            selected_review_row_cilium_ids=self._selected_review_row_cilium_ids,
            selected_review_cilium_id=self._selected_review_cilium_id,
            cilium_ids=self._cilium_ids,
            nucleus_ids=self._nucleus_ids,
            unlinked_cilium_ids=self._unlinked_cilium_ids,
            acceptable_suggestion_cilium_ids=self._acceptable_suggestion_cilium_ids,
            annotator_error_message=(
                lambda action: self._annotator_error_message(action=action)
            ),
            viewer_has_layer=self._viewer_has_layer,
            mark_pending_orphan=self.mark_pending_orphan,
            clear_link_selection=self._clear_link_selection,
            clear_pending=self._clear_pending_link_ids,
            pending_cilium_id_getter=lambda: self.pending_cilium_id,
            activate_mask_layer=lambda: self._activate_layer(self.state.layers.mask_layer),
            refresh_vectors=self._refresh_vectors,
            refresh_status=self._refresh_status,
            refresh_controls=self._refresh_controls,
            set_status_text=lambda text: self.status_label.setText(text),
            emit_link_changed=self._emit_user_link_changed,
            emit_selection_changed=self.selection_changed.emit,
            emit_edit_recorded=self.edit_recorded.emit,
            rederive_machine_records=(
                self._bootstrap_controller.rederive_machine_records
            ),
        )
        self._canvas_bindings = LinkCanvasBindingController(
            state=self.state,
            handle_cilium_click=self.handle_cilium_click,
            handle_nucleus_click=self.handle_nucleus_click,
        )
        self._defer_mask_paint_refresh = False
        self._refresh_coalescing_depth = 0
        self._refresh_pending = False
        self._cilium_centroid_cache: tuple[int, dict[int, np.ndarray]] = (0, {})
        self._nucleus_centroid_cache: tuple[int, dict[int, np.ndarray]] = (0, {})
        self._id_overlay_cache_signature: tuple[object, ...] | None = None
        self._review_id_overlay_controller = LinkReviewIdOverlayController(
            viewer=self.viewer,
            state=self.state,
            viewer_layer_controller_getter=lambda: self.viewer_layer_controller,
            active_getter=lambda: self._link_tab_active or self._enabled,
            viewer_has_layer=self._viewer_has_layer,
            id_overlay_cache_signature_getter=(
                lambda: self._id_overlay_cache_signature
            ),
            id_overlay_cache_signature_setter=(
                lambda value: setattr(self, "_id_overlay_cache_signature", value)
            ),
            source_layers_setter=(
                lambda value: setattr(self, "_id_overlay_source_layers", value)
            ),
            removal_layer_getter=lambda: self._id_overlay_removal_layer,
            removal_layer_setter=(
                lambda value: setattr(self, "_id_overlay_removal_layer", value)
            ),
            id_overlay_layer_getter=lambda: self.id_overlay_layer,
            id_overlay_layer_setter=lambda value: setattr(
                self,
                "id_overlay_layer",
                value,
            ),
            outline_layer_getter=lambda: self.id_text_outline_layer,
            outline_layer_setter=lambda value: setattr(
                self,
                "id_text_outline_layer",
                value,
            ),
            text_layer_getter=lambda: self.id_text_layer,
            text_layer_setter=lambda value: setattr(
                self,
                "id_text_layer",
                value,
            ),
            hatch_layer_getter=lambda: self.id_hatch_layer,
            hatch_layer_setter=lambda value: setattr(self, "id_hatch_layer", value),
            add_overlay_shapes_layer=lambda data, **kwargs: (
                self._add_overlay_shapes_layer(data, **kwargs)
            ),
            remove_overlay_layer=lambda layer, reason: self._remove_overlay_layer(
                layer,
                reason=reason,
            ),
            remove_outline_layer=lambda: self._remove_id_text_outline_layer(),
            remove_text_layer=lambda: self._remove_id_text_layer(),
            remove_hatch_layer=lambda: self._remove_id_hatch_layer(),
        )
        self._vector_overlay_controller = LinkVectorOverlayController(
            viewer=self.viewer,
            state=self.state,
            viewer_layer_controller_getter=lambda: self.viewer_layer_controller,
            link_tab_active_getter=lambda: self._link_tab_active,
            enabled_getter=lambda: self._enabled,
            vectors_layer_getter=lambda: self.vectors_layer,
            vectors_layer_setter=lambda value: setattr(self, "vectors_layer", value),
            suggestion_vectors_layer_getter=lambda: self.suggestion_vectors_layer,
            suggestion_vectors_layer_setter=lambda value: setattr(
                self,
                "suggestion_vectors_layer",
                value,
            ),
            suggestion_dash_layer_getter=lambda: self.suggestion_vector_dash_layer,
            suggestion_dash_layer_setter=lambda value: setattr(
                self,
                "suggestion_vector_dash_layer",
                value,
            ),
            cached_centroids=self._cached_centroids,
            active_estimator=self._active_estimator,
            is_accepted_parent_link=is_accepted_parent_link,
            add_overlay_shapes_layer=lambda data, **kwargs: (
                self._add_overlay_shapes_layer(data, **kwargs)
            ),
            remove_overlay_layer=lambda layer, **kwargs: self._remove_overlay_layer(
                layer,
                **kwargs,
            ),
        )
        # Cilium mask data and paint route to different slots; nucleus
        # paint drives one slot.
        self._cilium_mask_events = MaskLayerEventSubscription(
            {
                "data": self._on_mask_data_changed,
                "paint": self._on_mask_paint_changed,
            }
        )
        self._nucleus_paint_events = MaskLayerEventSubscription(
            {"paint": self._on_nucleus_paint_changed}
        )
        self._review_queue_controller = LinkReviewQueueController(
            state=self.state,
            review_queue_adapter_getter=(
                lambda: getattr(self, "_review_queue_adapter", None)
            ),
            review_filter_getter=lambda: self._link_review_filter,
            review_filter_setter=(
                lambda value: setattr(self, "_link_review_filter", value)
            ),
            cilium_ids=self._cilium_ids,
            nucleus_ids=self._nucleus_ids,
            drifted_reviewed_ids_getter=lambda: self._drifted_reviewed_cilium_ids,
            parent_review_display_map=self._parent_review_display_map,
            refresh_status=self._refresh_status,
            center_and_anchor_cilium=self._center_and_anchor_cilium,
            pending_cilium_id_getter=lambda: self.pending_cilium_id,
            beyond_limit_ids_getter=lambda: self._machine_links_beyond_limit,
            freed_withdrawn_ids_getter=lambda: self._freed_withdrawn_parents,
        )
        self._build_ui()
        self._connect_layer_events()
        self._refresh_status()

    @property
    def pending_cilium_id(self) -> int | None:
        return self._manual_assignment.pending_cilium_id

    @pending_cilium_id.setter
    def pending_cilium_id(self, value: int | None) -> None:
        self._manual_assignment.pending_cilium_id = value

    @property
    def pending_nucleus_id(self) -> int | None:
        return self._manual_assignment.pending_nucleus_id

    @pending_nucleus_id.setter
    def pending_nucleus_id(self, value: int | None) -> None:
        self._manual_assignment.pending_nucleus_id = value

    # UI construction --------------------------------------------------

    def _build_ui(self) -> None:
        # The dock hosts this section inside its own "Parent links" box, so
        # the body is a plain container with no title or border of its own.
        group = QWidget(self)
        group.setObjectName("CiliaSCOPELinkReviewBody")
        self.content_group = group
        layout = QVBoxLayout(group)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.review_status_group = self._build_review_status_group()
        layout.addWidget(self.review_status_group)
        # The review queue is user-resizable through a drag handle at its
        # bottom, so it takes no layout stretch: its height is the
        # annotator's to set.
        layout.addWidget(self._build_review_queue_group())
        # Suggested links come before manual assignment: accepting or
        # discarding a suggestion is the common move, hand-linking the rare one.
        layout.addWidget(self._build_suggestions_group())
        layout.addWidget(self._build_manual_review_group())
        layout.addWidget(self._build_display_group())
        layout.addWidget(self._build_reset_group())
        layout.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        predict_button = set_button_role(QPushButton("Open Find objects", self), "primary")
        # The call to action navigates to Find objects rather than running a
        # prediction, because this surface performs no prediction of its own.
        predict_button.clicked.connect(self.predict_requested.emit)
        # One line and the button that goes to where cilia are found.
        self.empty_state_banner = EmptyStateBanner(
            "No parent links to review",
            "",
            (predict_button,),
            parent=self,
        )
        self.empty_state_banner.reason_label.setVisible(False)
        outer.addWidget(self.empty_state_banner)
        outer.addWidget(group)
        self.set_scope("persistent")
        self.set_base_endpoint_estimator("centroid")
        self._refresh_controls()

    def _build_review_status_group(self) -> QWidget:
        group = LinkReviewStatusGroup(
            muted_color=self._theme_broker.colors.muted,
            parent=self,
        )
        self.reviewed_status_label = group.reviewed_status_label
        self.needs_review_status_label = group.needs_review_status_label
        self.suggested_status_label = group.suggested_status_label
        self.status_label = group.status_label
        self._theme_broker.theme_changed.connect(
            lambda _theme: group.set_status_label_muted_color(
                self._theme_broker.colors.muted
            )
        )
        return group

    def _build_review_queue_group(self) -> QWidget:
        group = LinkReviewQueueGroup(
            active_filter=self._link_review_filter,
            on_filter_clicked=self._on_review_filter_clicked,
            on_sort_changed=self._on_review_sort_changed,
            on_table_cell_clicked=self._on_review_table_cell_clicked,
            on_table_selection_changed=self._on_review_table_selection_changed,
            parent=self,
        )
        self._review_queue_group = group
        self._review_queue_adapter = LinkReviewQueueAdapter(group)
        self.review_queue_header_label = group.review_queue_header_label
        self.review_filter_group = group.review_filter_group
        self.review_filter_buttons = group.review_filter_buttons
        self.review_sort_combo = group.review_sort_combo
        self.review_table = group.review_table
        return group

    def _build_manual_review_group(self) -> QWidget:
        group = LinkManualReviewGroup(
            on_select_next=self.next_unreviewed,
            on_mark_orphan=self._mark_selected_orphans,
            on_clear_selected_link=self._clear_selected_link,
            parent=self,
        )
        self._manual_review_group = group
        self.current_link_selection_row = group.current_link_selection_row
        self.current_link_selection_label = group.current_link_selection_label
        self._apply_current_link_selection_style()
        self._theme_broker.theme_changed.connect(
            lambda _theme: self._apply_current_link_selection_style()
        )
        self.show_next_unlinked_button = group.show_next_unlinked_button
        self.mark_orphan_button = group.mark_orphan_button
        self.clear_selected_link_button = group.clear_selected_link_button
        return group

    def _build_suggestions_group(self) -> QGroupBox:
        group = LinkSuggestionControlsGroup(
            max_distance_um=_DEFAULT_MAX_LINK_DISTANCE_UM,
            on_suggest_clicked=self._repredict_links,
            on_discard_suggestions=self._discard_suggestions,
            on_accept_remaining_clicked=self.accept_remaining_suggestions,
            on_mark_remaining_orphans_clicked=self._mark_remaining_as_orphans,
            on_distance_filter_toggled=self._on_proximity_filter_toggled,
            on_max_distance_changed=self._on_proximity_filter_changed,
            on_open_find_objects=self.predict_requested.emit,
            parent=self,
        )
        self.suggestion_controls_group = group
        self.missing_nucleus_notice = group.missing_nucleus_notice
        self.open_find_objects_button = group.open_find_objects_button
        self.assign_by_proximity_button = group.assign_by_proximity_button
        # Two names for one button: ``repredict_links_button`` reads as the
        # action, ``assign_by_proximity_button`` is what the wiring and
        # refresh policy address it by.
        self.repredict_links_button = group.assign_by_proximity_button
        self.discard_suggestions_button = group.discard_suggestions_button
        self.accept_remaining_button = group.accept_remaining_button
        self.mark_remaining_as_orphans_button = group.mark_remaining_as_orphans_button
        self.proximity_filter_checkbox = group.proximity_filter_checkbox
        self.proximity_max_distance_label = group.proximity_max_distance_label
        self.proximity_max_distance_um_spin = group.proximity_max_distance_um_spin
        return group

    def _build_display_group(self) -> QGroupBox:
        group = LinkDisplayGroup(
            estimator_ids=tuple(
                estimator.estimator_id
                for estimator in self._base_endpoint_kind.estimators
            ),
            on_estimator_changed=self._on_estimator_changed,
            parent=self,
        )
        self.estimator_combo = group.estimator_combo
        self.estimator_label = group.estimator_label
        self.display_group = group
        return group

    def _build_reset_group(self) -> QWidget:
        group = LinkResetGroup(
            on_clear_all_links=self._clear_all_links,
            parent=self,
        )
        self.clear_button = group.clear_button
        return group

    # Public lifecycle -------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def selected_scope(self) -> str:
        return self._scope

    def on_sample_loaded(self) -> None:
        self._cilium_mask_events.disconnect()
        self._nucleus_paint_events.disconnect()
        self.clear_history()
        self._disable_internal()
        self.state.link.clear()
        # Reviewed-link drift flags are per-sample: a leftover id would make a
        # same-id cilium on the next image render as "suggestion outdated"
        # before any proximity vote has run. Clear in place so the controllers
        # that captured this set by reference keep observing the same object.
        self._drifted_reviewed_cilium_ids.clear()
        if self.vectors_layer is not None:
            self._remove_vectors_layer()
        if self.suggestion_vectors_layer is not None:
            self._remove_suggestion_vectors_layer()
        if self.suggestion_vector_dash_layer is not None:
            self._remove_suggestion_vector_dash_layer()
        if self.id_overlay_layer is not None:
            self._remove_id_overlay_layer()
        if self.id_text_outline_layer is not None:
            self._remove_id_text_outline_layer()
        if self.id_text_layer is not None:
            self._remove_id_text_layer()
        if self.id_hatch_layer is not None:
            self._remove_id_hatch_layer()
        # The removals above are guarded on the section's cached layer
        # references. A napari ``removed`` event during finalize or a
        # workspace switch can null one of those references while the
        # overlay layer is still in the viewer, so the guard skips a live
        # layer and it leaks into the next loaded sample. Sweep the viewer
        # by the overlays' stable names as a backstop that does not depend
        # on a reference that may have gone stale.
        self._remove_stale_parent_link_overlay_layers()
        self._refresh_status()

    def _remove_stale_parent_link_overlay_layers(self) -> None:
        """Remove any parent-link overlay layer still present in the viewer.

        Viewer-anchored backstop to the reference-guarded teardown in
        :meth:`on_sample_loaded`. Matches on the overlays' stable layer
        names (the vector and review-ID overlay sets) so a parent-link
        overlay cannot survive a sample transition when the section's
        cached reference to it was nulled out from under the guard.
        """

        layers = getattr(self.viewer, "layers", None)
        if layers is None:
            return
        overlay_names = (*VECTOR_OVERLAY_LAYER_NAMES, *REVIEW_ID_OVERLAY_LAYER_NAMES)
        stale = [
            layer
            for layer in list(layers)
            if getattr(layer, "name", None) in overlay_names
        ]
        for layer in stale:
            self._remove_overlay_layer(
                layer,
                reason="sample transition stale parent-link overlay sweep",
                fallback_name=getattr(layer, "name", None),
            )

    def set_link_tab_active(self, active: bool) -> None:
        self._link_tab_active = bool(active)
        if not self._link_tab_active:
            if self._enabled:
                self._disable_internal()
            self._remove_suggestion_vector_dash_layer()
            self._refresh_id_overlay()
            self._apply_vector_layer_tab_visibility()
            return
        self._sync_link_tab_review_activation()
        self._refresh_id_overlay()
        self._apply_vector_layer_tab_visibility()
        self._refresh_rule_difference_notice()

    def on_schema_selected(self) -> None:
        """Hook invoked by the widget when a mask schema is selected.

        Subscribes to the cilium mask layer's paint and data events so
        the bulk-button enable state and the not-decided count in the status text
        track live annotator edits rather than the state at last refresh.
        The composed widget can defer paint refreshes during brush strokes
        and trigger one consolidated refresh itself.
        """
        self._cilium_mask_events.connect(self.state.layers.mask_layer)
        if self.state.layers.nucleus_mask_layer is not None:
            self._nucleus_paint_events.connect(self.state.layers.nucleus_mask_layer)
        self._rule_difference_masks_changed = True
        self.refresh_controls()

    def _on_mask_data_changed(self, _event=None) -> None:
        self._cilium_centroid_cache = (0, {})
        self._nucleus_centroid_cache = (0, {})
        self.invalidate_overlay_cache()
        self.state.invalidate_label_cache()
        self._sync_link_tab_review_activation()
        self.refresh_controls()

    def _on_mask_paint_changed(self, _event=None) -> None:
        self._cilium_centroid_cache = (0, {})
        self.invalidate_overlay_cache()
        self.state.invalidate_label_cache("cilium")
        if self._defer_mask_paint_refresh:
            return
        self.refresh_controls()

    def _on_nucleus_paint_changed(self, _event=None) -> None:
        self._nucleus_centroid_cache = (0, {})
        self.invalidate_overlay_cache()
        self.state.invalidate_label_cache("nucleus")
        self._refresh_vectors()
        self.refresh_controls()

    def invalidate_centroid_cache(self, target: str | None = None) -> None:
        if target is None or target == "cilium":
            self._cilium_centroid_cache = (0, {})
        if target is None or target == "nucleus":
            self._nucleus_centroid_cache = (0, {})
        self.invalidate_overlay_cache()

    def invalidate_overlay_cache(self) -> None:
        self._id_overlay_cache_signature = None
        self._rule_difference_masks_changed = True

    def _show_rule_difference(self, text: str) -> None:
        """Append ``text`` to the repredict action's tooltip, after its own reason."""

        base = getattr(self, "_find_links_tooltip", "")
        self.assign_by_proximity_button.setToolTip(
            " ".join(part for part in (base, text) if part)
        )

    def _refresh_rule_difference_notice(self) -> None:
        """Say in the repredict action's tooltip how many suggestions the rule would change.

        Stored proximity records (a suggested link, no nucleus in range, a
        withdrawn parent) can hold an outcome the rule would not give on
        the masks as they are now: one made under another distance cap or
        object type, or one left in place after a neighbouring object was
        edited. The count is true for the masks, links, distance cap and
        object type when it is computed, and nothing is added when it is
        zero. While another page is in front nothing is computed; the
        count is brought up to date when Parent links comes back.
        """

        if not hasattr(self, "suggestion_controls_group"):
            return
        if not self._has_layer_prerequisites():
            self._rule_difference_count = 0
            self._rule_difference_key = None
            self._show_rule_difference("")
            return
        if not self._link_tab_active:
            self._show_rule_difference(
                present_rule_difference_notice(self._rule_difference_count)
            )
            return
        pixel_size = getattr(self.state, "pixel_size", None)
        key = (
            self._max_link_distance_px(),
            # No vote is taken while the pixel size is in doubt, so the count
            # is zero then; confirming the same value leaves the distance cap
            # unchanged and must still bring the count up to date.
            bool(pixel_size is not None and pixel_size.plausibility_unresolved),
            # Accepting or rejecting a nucleus object changes which nuclei
            # the vote reads without changing a mask.
            tuple(
                sorted(
                    (int(nucleus_id), str(getattr(item, "review_status", "")))
                    for nucleus_id, item in self.state.nucleus_objects.items()
                )
            ),
            self._allow_multiple_cilia_per_nucleus(),
            tuple(sorted(self._nucleus_ids())),
            tuple(
                sorted(
                    (int(cilium_id), link.parent_nucleus_id, link.assignment_source)
                    for cilium_id, link in self.state.link.links.items()
                )
            ),
        )
        if self._rule_difference_masks_changed or key != self._rule_difference_key:
            self._rule_difference_count = (
                self._bootstrap_controller.suggestions_differing_from_rule()
            )
            self._rule_difference_key = key
            self._rule_difference_masks_changed = False
        self._show_rule_difference(
            present_rule_difference_notice(self._rule_difference_count)
        )

    def _cached_centroids(self, namespace: str) -> dict[int, np.ndarray]:
        if namespace == "nucleus" and self.state.nucleus_object_masks:
            accepted_ids = set(self._nucleus_ids())
            # Centroids come from each object's bounding-box-local mask
            # plus its origin; allocating a full canvas per nucleus here
            # cost seconds per refresh on a real field of view.
            return bbox_mask_centroids(
                {
                    object_id: mask
                    for object_id, mask in self.state.nucleus_object_masks.items()
                    if int(object_id) in accepted_ids
                }
            )
        layer = (
            self.state.layers.mask_layer
            if namespace == "cilium"
            else self.state.layers.nucleus_mask_layer
        )
        if layer is None:
            return {}
        data = np.asarray(layer.data)
        # The id-based cache assumes all in-place label edits flow through
        # paint/data events that call invalidate_centroid_cache.
        data_id = id(data)
        if namespace == "cilium":
            if self._cilium_centroid_cache[0] == data_id:
                return self._cilium_centroid_cache[1]
            centroids = label_centroids(data)
            self._cilium_centroid_cache = (data_id, centroids)
        else:
            if self._nucleus_centroid_cache[0] == data_id:
                return self._nucleus_centroid_cache[1]
            centroids = label_centroids(data)
            self._nucleus_centroid_cache = (data_id, centroids)
        return centroids

    def set_mask_paint_refresh_deferred(self, deferred: bool) -> None:
        self._defer_mask_paint_refresh = bool(deferred)

    def rehydrate_from_state(self) -> None:
        """Redraw the Vectors layer from links that were read from storage.

        The state holds the links a package or a working copy stored, and
        they are drawn as stored. A stored link that the proximity vote
        would assign differently under the current distance cap stays in
        place: opening an image is not an edit, so nothing here removes
        or replaces a link record.
        """
        self.clear_history()
        self._cilium_mask_events.connect(self.state.layers.mask_layer)
        if self.state.layers.nucleus_mask_layer is not None:
            self._nucleus_paint_events.connect(self.state.layers.nucleus_mask_layer)
        self.pending_cilium_id = None
        self.pending_nucleus_id = None
        self._rule_difference_masks_changed = True
        self._proximity_controller.refresh_hints_for_stored_links()
        self.refresh_controls()

    @contextmanager
    def coalesce_refreshes(self) -> Iterator[None]:
        """Render the relationship surface once after a compound state load."""

        self._refresh_coalescing_depth += 1
        try:
            yield
        finally:
            self._refresh_coalescing_depth -= 1
            if self._refresh_coalescing_depth == 0 and self._refresh_pending:
                self._refresh_pending = False
                self.refresh_controls()

    def refresh_controls(self) -> None:
        if self._refresh_coalescing_depth:
            self._refresh_pending = True
            return
        self._refresh_vectors()
        self._refresh_status()

    def clear_pending_anchor(self) -> None:
        if self.pending_cilium_id is None and self.pending_nucleus_id is None:
            return
        self.pending_cilium_id = None
        self.pending_nucleus_id = None
        self._clear_link_selection()
        self._refresh_status()
        self.selection_changed.emit()

    def clear_history(self) -> None:
        self._history.clear()

    def _emit_automatic_link_changed(self) -> None:
        """Report a derived link refresh without claiming a hand edit."""

        self.link_changed.emit()
        self.automatic_link_changed.emit()

    def _emit_user_link_changed(self) -> None:
        """Report a relationship decision authored by the annotator."""

        self.link_changed.emit()
        self.user_link_changed.emit()

    def clear_history_for_layer(self, layer: object) -> None:
        self._history.clear_for_layer(layer)

    def latest_workspace_token(self) -> int | None:
        return self._history.latest_token()

    def undo(self, token: object | None = None) -> bool:
        if not self._history.undo(
            self.state,
            token=token,
        ):
            self._refresh_status()
            return False
        self.pending_cilium_id = None
        self._clear_link_selection()
        self._refresh_vectors()
        self._refresh_status()
        self._emit_user_link_changed()
        self.selection_changed.emit()
        return True

    def can_undo(self, token: object | None = None) -> bool:
        return self._history.can_undo(self.state, token=token)

    def _on_proximity_filter_changed(self, _value: float) -> None:
        self._reapply_proximity_under_current_cap()
        self._refresh_controls()

    def _on_proximity_filter_toggled(self, _enabled: bool) -> None:
        self._reapply_proximity_under_current_cap()
        self._refresh_controls()

    def _reapply_proximity_under_current_cap(self) -> None:
        self._bootstrap_controller.reapply_proximity_under_current_cap()

    def carry_cascade_links(self, parentage) -> bool:
        """Carry a cascade run's links onto the nuclei and cilia on the canvas."""

        return self._bootstrap_controller.carry_cascade_links(parentage)

    def bootstrap_predicted_parent_links(
        self, *, record_history: bool = True
    ) -> bool:
        # The automatic run (after a mask edit, after a prediction, before
        # an export): every machine record is derived again, a person's
        # links and orphan marks stay.
        return self._bootstrap_controller.bootstrap_predicted_parent_links(
            record_history=record_history,
        )

    def rerun_rule_keeping(self, cilium_ids) -> bool:
        """Run the proximity rule with the named cilia left as they are; see
        :meth:`LinkBootstrapController.rerun_rule_keeping`."""

        return self._bootstrap_controller.rerun_rule_keeping(cilium_ids)

    def proximity_recipe_id(self) -> str:
        """The recipe id a proximity bootstrap stamps under the current cardinality."""
        return proximity_recipe_id(
            allow_multiple_cilia_per_nucleus=self._allow_multiple_cilia_per_nucleus()
        )

    def enable(self) -> None:
        """Public API: request that parent-review interaction turns on."""
        self.set_review_enabled(True)

    def disable(self) -> None:
        """Public API: request that parent-review interaction turns off."""
        self.set_review_enabled(False)

    def is_review_enable_allowed(self) -> bool:
        """True when ``set_review_enabled(True)`` will actually activate.

        Layer-access prerequisites must be satisfied, unless the interaction
        is already active and only the disable path is being gated.
        """
        return self._review_enable_allowed

    def set_review_enabled(self, enabled: bool) -> None:
        """Toggle parent-review interaction without going through Qt.

        Layer prerequisites are checked before activating; if they are
        missing the call is rejected and the section transitions to disabled.
        Disabling delegates to ``_disable_internal`` so callbacks and pending
        anchors are released along with the state flag.
        """
        if enabled:
            if not self._has_layer_prerequisites():
                if self._enabled:
                    self._set_review_enabled_state(False)
                self._refresh_status()
                return
            if self._enabled:
                return
            self._set_review_enabled_state(True)
            self._bind_napari_callbacks()
            self._activate_layer(self.state.layers.mask_layer)
        else:
            if not self._enabled:
                return
            self._disable_internal()
        self._refresh_status()

    def _set_review_enabled_state(self, enabled: bool) -> None:
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self.review_enabled_changed.emit(enabled)

    def set_scope(self, scope: str) -> None:
        if scope not in _ALLOWED_SCOPES:
            raise ValueError(f"scope must be one of {list(_ALLOWED_SCOPES)}, got {scope!r}")
        self._scope = scope

    def set_base_endpoint_estimator(self, estimator_id: str) -> None:
        estimator_ids = [
            estimator.estimator_id for estimator in self._base_endpoint_kind.estimators
        ]
        if estimator_id not in estimator_ids:
            raise ValueError(f"estimator_id must be one of {estimator_ids}, got {estimator_id!r}")
        self._base_endpoint_estimator_id = estimator_id
        try:
            self.estimator_combo.blockSignals(True)
            self.estimator_combo.setCurrentIndex(self.estimator_combo.findData(estimator_id))
        finally:
            self.estimator_combo.blockSignals(False)
        self._refresh_estimator_options()
        self._refresh_vectors()

    # Click handlers (testable) ---------------------------------------

    def handle_cilium_click(self, row: int, col: int) -> None:
        self._manual_assignment.handle_cilium_click(row, col)

    def handle_nucleus_click(self, row: int, col: int) -> None:
        self._manual_assignment.handle_nucleus_click(row, col)

    def _nucleus_id_at(self, *, row: int, col: int) -> int | None:
        if self.state.nucleus_object_masks:
            accepted_ids = {
                int(nucleus_id)
                for nucleus_id, nucleus_object in self.state.nucleus_objects.items()
                if nucleus_object.review_status == ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
            }
            hits = [
                nucleus_id
                for nucleus_id in object_ids_covering_point(
                    {
                        nucleus_id: mask
                        for nucleus_id, mask in self.state.nucleus_object_masks.items()
                        if int(nucleus_id) in accepted_ids
                    },
                    row,
                    col,
                )
            ]
            if not hits:
                return 0
            active_id = getattr(self.state, "active_nucleus_object_id", None)
            if active_id is not None and int(active_id) in hits:
                return int(active_id)
            if len(hits) == 1:
                return hits[0]
            self.status_label.setText("Two nuclei overlap here; click where only one is.")
            return None
        return self._label_at(self.state.layers.nucleus_mask_layer, row, col)

    def mark_pending_orphan(self) -> None:
        self._manual_assignment.mark_pending_orphan()

    def _clear_pending_link_ids(self) -> None:
        self.pending_cilium_id = None
        self.pending_nucleus_id = None

    def _mark_selected_orphans(self) -> None:
        self._bulk_assignment.mark_selected_orphans()

    def _orphan_target_cilium_id(self) -> int | None:
        cilium_id = self._selected_review_cilium_id()
        if cilium_id is None:
            return None
        if int(cilium_id) not in set(self._cilium_ids()):
            return None
        return int(cilium_id)

    # Internal helpers -------------------------------------------------

    def _sync_link_tab_review_activation(self) -> None:
        if not self._link_tab_active:
            return
        if not self._has_layer_prerequisites():
            if self._enabled:
                self._disable_internal()
            return
        if self._enabled and not self._callbacks_need_rebind():
            return
        self._bind_napari_callbacks()
        self._activate_layer(self.state.layers.mask_layer)
        self._set_review_enabled_state(True)

    def _on_estimator_changed(self, estimator_id: str) -> None:
        if estimator_id:
            self._base_endpoint_estimator_id = estimator_id
            self._refresh_vectors()

    def _apply_current_link_selection_style(self) -> None:
        self._manual_review_group.set_current_selection_label_style(
            foreground_color=self._theme_broker.colors.foreground,
            font_weight=tokens.section_header_font_weight,
            font_size_px=tokens.section_header_font_size_px,
        )

    def disable_review(self) -> None:
        """Public API: disable link review mode."""
        self._disable_internal()
        self._refresh_status()

    def _disable_internal(self) -> None:
        self.pending_cilium_id = None
        self.pending_nucleus_id = None
        self._unbind_napari_callbacks()
        for layer in (self.state.layers.mask_layer, self.state.layers.nucleus_mask_layer):
            if getattr(layer, "mode", None) == "pick":
                set_layer_mode(layer, "pan_zoom")
        self._set_review_enabled_state(False)

    def _clear_all_links(self) -> None:
        self._bulk_assignment.clear_all_links()

    def _label_at(self, layer, row: int, col: int) -> int:
        data = np.asarray(layer.data)
        h, w = data.shape
        if not (0 <= row < h and 0 <= col < w):
            return 0
        return int(data[int(row), int(col)])

    def _refresh_status(self) -> None:
        # Worked out once per refresh: every row, badge and count below
        # reads it, and records change only through actions that refresh.
        can_vote = (
            self._has_layer_prerequisites()
            and not self.state.pixel_size.plausibility_unresolved
        )
        self._machine_links_beyond_limit = (
            self._bootstrap_controller.machine_links_beyond_limit()
            if can_vote
            else frozenset()
        )
        self._freed_withdrawn_parents = (
            self._bootstrap_controller.withdrawn_parents_no_longer_withdrawn()
            if can_vote
            else frozenset()
        )
        self._refresh_estimator_options()
        self._refresh_controls()
        self._refresh_id_overlay()
        self._refresh_review_table()
        self._refresh_review_status_labels()
        mismatch = self._mask_size_mismatch()
        # The vote over accepted nucleus objects is taken again in every
        # refresh (see the counts above), so its reason is current here.
        vote_issue = (
            self._proximity_controller.vote_unavailable_reason
            if can_vote and self.state.nucleus_objects
            else None
        )
        # The footer holds only a problem that stops links being suggested;
        # the counts above say what is left to decide.
        self.status_label.setText(mismatch or vote_issue or "")

    def _refresh_review_status_labels(self) -> None:
        if not hasattr(self, "reviewed_status_label"):
            return
        tally = self._review_tally()
        has_cilium_mask = self.state.layers.mask_layer is not None
        self.review_status_group.populate_review_status_labels(
            present_link_review_status_labels(
                tally=tally,
                has_cilium_mask=has_cilium_mask,
            )
        )
        self.review_title_note_changed.emit(
            link_review_title_note(tally, has_cilium_mask=has_cilium_mask)
        )

    def review_title_note(self) -> str:
        """The review counts as the folded Parent links title shows them."""

        return link_review_title_note(
            self._review_tally(),
            has_cilium_mask=self.state.layers.mask_layer is not None,
        )

    def _review_tally(self) -> LinkReviewTally:
        """Done, Open and Suggested over every review row, as the count labels show them."""

        return tally_link_review_rows(
            self._review_row_provider(display={}, review_filter="all").filtered_rows(
                sort_id=None
            )
        )

    def _refresh_controls(self) -> None:
        self._sync_link_tab_review_activation()
        annotator = self._annotator_text()
        annotator_present = bool(annotator)
        annotator_valid = annotator_present and not is_unacceptable_annotator_identity(annotator)
        has_prerequisites = self._has_layer_prerequisites()
        has_cilium_layer = self._viewer_has_layer(self.state.layers.mask_layer)
        self._refresh_empty_state_visibility(has_cilium_layer=has_cilium_layer)
        self.review_filter_buttons["suggested"].setVisible(has_prerequisites)
        if not has_prerequisites and self._link_review_filter == "suggested":
            self._link_review_filter = "unreviewed"
            self.review_filter_buttons["unreviewed"].setChecked(True)
        if not has_prerequisites:
            self.pending_nucleus_id = None
            self._unbind_napari_callbacks()
        elif self._enabled and self._callbacks_need_rebind():
            self._bind_napari_callbacks()
        self._review_enable_allowed = has_prerequisites or self._enabled
        has_links_or_suggestions = bool(self.state.link.links)
        selected_row_ids = self._selected_review_row_cilium_ids()
        selected_id = self._selected_review_cilium_id()
        selected_action_ids = selected_row_ids or (
            [int(selected_id)] if selected_id is not None else []
        )
        multiple_selected = len(selected_row_ids) > 1
        self._refresh_current_selection_row(
            selected_row_ids=selected_row_ids,
            selected_id=selected_id,
        )
        live_ids = set(self._cilium_ids())
        orphan_target = self._orphan_target_cilium_id()
        orphan_action_ids = selected_row_ids or (
            [orphan_target] if orphan_target is not None else []
        )
        can_mark_orphan = (
            has_cilium_layer
            and bool(orphan_action_ids)
            and all(int(candidate_id) in live_ids for candidate_id in orphan_action_ids)
            and annotator_valid
        )
        can_clear_selected = any(
            int(candidate_id) in self.state.link.links
            for candidate_id in selected_action_ids
        )
        # The navigation button also visits proximity-assigned records
        # because those suggestions still need human review.
        has_unlinked = bool(self._unlinked_cilium_ids())
        has_parent_review = bool(self._needs_parent_review_cilium_ids())
        acceptable_suggestions = self._acceptable_suggestion_cilium_ids()
        # A machine suggestion is any record with a machine assignment
        # source (the complement of human review and explicit orphan
        # claims), whether or not it names a parent.
        has_suggestions = any(
            not is_human_reviewed_parent_link(link)
            and not is_explicit_parent_absence(link)
            for link in self.state.link.links.values()
        )
        pixel_size_plausibility_issue = (
            self.state.pixel_size.plausibility_message
            if self.state.pixel_size.plausibility_unresolved
            else None
        )

        view = link_controls_presentation_for(
            LinkControlInputs(
                has_prerequisites=has_prerequisites,
                enabled=self._enabled,
                annotator_present=annotator_present,
                annotator_valid=annotator_valid,
                has_links_or_suggestions=has_links_or_suggestions,
                has_cilium_layer=has_cilium_layer,
                multiple_selected=multiple_selected,
                selection_visible=bool(selected_action_ids),
                selected_id_present=selected_id is not None,
                selected_id_live=(
                    selected_id is not None and int(selected_id) in live_ids
                ),
                can_clear_selected=bool(can_clear_selected),
                has_unlinked=has_unlinked,
                has_parent_review=has_parent_review,
                has_acceptable_suggestions=bool(acceptable_suggestions),
                has_suggestions=has_suggestions,
                can_mark_orphan=can_mark_orphan,
                orphan_target_present=orphan_target is not None,
                pixel_size_plausibility_issue=pixel_size_plausibility_issue,
            )
        )

        self.mark_orphan_button.setText(view.mark_orphan_button_text)
        self.clear_selected_link_button.setText(view.clear_selected_link_button_text)
        for control, control_state in (
            (self.clear_button, view.clear_button),
            (self.mark_orphan_button, view.mark_orphan_button),
            (self.clear_selected_link_button, view.clear_selected_link_button),
            (self.assign_by_proximity_button, view.assign_by_proximity_button),
            (self.discard_suggestions_button, view.discard_suggestions_button),
            (self.accept_remaining_button, view.accept_remaining_button),
            (
                self.mark_remaining_as_orphans_button,
                view.mark_remaining_as_orphans_button,
            ),
            (self.show_next_unlinked_button, view.show_next_unlinked_button),
        ):
            _apply_control_state(control, control_state)
        self._find_links_tooltip = view.assign_by_proximity_button.tooltip
        # The missing-nucleus line and its route to Find objects are for an
        # image that has a nucleus stain but no nucleus mask. An image with no
        # nucleus stain has no nuclei to find and its cilia need no parent; a
        # nucleus mask of another size than the cilium mask is reported in
        # the footer.
        nucleus_channel_bound = NUCLEUS_RUNNER_BINDING.required_marker_id in tuple(
            self.state.channel_marker_ids or ()
        )
        self.suggestion_controls_group.set_nucleus_suggestion_controls_visible(
            has_prerequisites,
            show_missing_nucleus=(
                not has_prerequisites
                and nucleus_channel_bound
                and self._mask_size_mismatch() is None
            ),
        )
        self._refresh_rule_difference_notice()

        self.proximity_max_distance_um_spin.setEnabled(
            self.proximity_filter_checkbox.isChecked()
        )
        self.proximity_filter_checkbox.setToolTip(view.proximity_filter_tooltip)
        self.proximity_max_distance_um_spin.setToolTip(view.proximity_filter_tooltip)

    def _refresh_current_selection_row(
        self,
        *,
        selected_row_ids: list[int],
        selected_id: int | None,
    ) -> None:
        if not hasattr(self, "_manual_review_group"):
            return
        selected_cilium_handle: str | None = None
        review_state: str | None = None
        link_state: str | None = None
        parent: str | None = None
        absence = ""
        if selected_id is not None:
            cilium_id = int(selected_id)
            selected_cilium_handle = self._review_handle_words("cilium", cilium_id)
            link_state = self._review_queue_controller.review_row_state_for_record(
                cilium_id
            )
            review_state = display_link_review_state(link_state)
            parent = link_parent_display(
                self.state.link.links.get(cilium_id),
                display=self._parent_review_display_map(),
            )
            absence = link_parent_absence_text(
                self.state.link.links.get(cilium_id),
                nucleus_freed=int(cilium_id) in self._freed_withdrawn_parents,
            )
        pending_nucleus_handle: str | None = None
        if selected_id is None and self.pending_nucleus_id is not None:
            nucleus_id = int(self.pending_nucleus_id)
            pending_nucleus_handle = self._review_handle_words("nucleus", nucleus_id)
        self._manual_review_group.populate_current_selection_row(
            present_link_current_selection_row(
                selected_row_ids=selected_row_ids,
                selected_id=selected_id,
                selected_cilium_handle=selected_cilium_handle,
                review_state=review_state,
                parent=parent,
                pending_nucleus_handle=pending_nucleus_handle,
                absence=absence,
                link_state=link_state,
            )
        )

    def _refresh_empty_state_visibility(self, *, has_cilium_layer: bool) -> None:
        self.empty_state_banner.setVisible(not has_cilium_layer)
        self.content_group.setVisible(has_cilium_layer)

    def _on_review_filter_clicked(self, button: QPushButton) -> None:
        self._review_queue_controller.on_review_filter_clicked(
            button,
            valid_filters=_LINK_REVIEW_FILTERS,
        )

    def _on_review_sort_changed(self, _index: int) -> None:
        self._review_queue_controller.on_review_sort_changed(_index)

    def _refresh_review_table(self) -> None:
        self._review_queue_controller.refresh_review_table()

    def _review_row_provider(
        self,
        *,
        display: dict[tuple[str, int], tuple[str, str]] | None = None,
        review_filter: str | None = None,
    ) -> LinkReviewRowProvider:
        return self._review_queue_controller.review_row_provider(
            display=display,
            review_filter=review_filter,
        )

    def _link_review_state(self, cilium_id: int) -> str:
        return self._review_queue_controller.link_review_state(cilium_id)

    def _on_review_table_cell_clicked(self, row: int, _column: int) -> None:
        self._review_queue_controller.on_review_table_cell_clicked(row, _column)

    def _on_review_table_selection_changed(self) -> None:
        self._refresh_controls()

    def _selected_review_row_cilium_id(self) -> int | None:
        return self._review_queue_controller.selected_review_row_cilium_id()

    def _selected_review_row_cilium_ids(self) -> list[int]:
        return self._review_queue_controller.selected_review_row_cilium_ids()

    def _selected_review_cilium_id(self) -> int | None:
        row_id = self._selected_review_row_cilium_id()
        if row_id is not None:
            return row_id
        if self.pending_cilium_id is not None:
            return int(self.pending_cilium_id)
        if not self._link_tab_active:
            return None
        live = set(self._cilium_ids())
        if len(self.state.selected_ids) == 1:
            candidate = int(self.state.selected_ids[0])
            if candidate in live:
                return candidate
        return None

    def _clear_selected_link(self) -> None:
        self._bulk_assignment.clear_selected_link()

    def _has_layer_prerequisites(self) -> bool:
        """Whether cilia can be linked to nuclei: both masks are open and of one size.

        The proximity rule reads the two masks pixel for pixel, so masks of
        different sizes (a nucleus mask imported from another image, say)
        give it nothing to compare; ``_mask_size_mismatch`` says why.
        """

        return (
            self._viewer_has_layer(self.state.layers.mask_layer)
            and self._viewer_has_layer(self.state.layers.nucleus_mask_layer)
            and self._mask_size_mismatch() is None
        )

    def _mask_size_mismatch(self) -> str | None:
        """A sentence saying the cilium and nucleus masks differ in size, or ``None``."""

        layers = self.state.layers
        if layers.mask_layer is None or layers.nucleus_mask_layer is None:
            return None
        cilium_shape = tuple(np.shape(layers.mask_layer.data))
        nucleus_shape = tuple(np.shape(layers.nucleus_mask_layer.data))
        if cilium_shape == nucleus_shape:
            return None

        def size(shape: tuple[int, ...]) -> str:
            return " × ".join(str(int(extent)) for extent in shape) + " px"

        return (
            f"The cilium mask ({size(cilium_shape)}) and the nucleus mask "
            f"({size(nucleus_shape)}) are different sizes, so cilia cannot be "
            "linked to nuclei; open or draw a nucleus mask for this image."
        )

    def _cilium_ids(self) -> list[int]:
        return list(cilium_ids_for_state(self.state))

    def _unlinked_cilium_ids(self) -> list[int]:
        return open_parent_decision_cilium_ids(
            self.state.link.links, self._cilium_ids()
        )

    def _needs_parent_review_cilium_ids(self) -> list[int]:
        return self._review_queue_controller.needs_parent_review_cilium_ids()

    def _acceptable_suggestion_cilium_ids(self) -> list[int]:
        return acceptable_parent_link_suggestion_ids(
            parent_links=self.state.link.links,
            cilium_ids=self._cilium_ids(),
            nucleus_ids=self._nucleus_ids(),
        )

    def _nucleus_ids(self) -> set[int]:
        return nucleus_ids_for_state(self.state)

    def _repredict_links(self) -> None:
        """Run the proximity rule again over every cilium no person decided.

        Every suggestion is replaced by the record the rule writes on the
        masks as they are now (a parent, no nucleus in range, a withdrawn
        parent), so the stored suggestions reflect current geometry.
        Annotator links and explicit orphan marks are preserved.
        """
        self._bootstrap_controller.bootstrap_predicted_parent_links(
            record_history=True,
        )
        self._refresh_controls()

    def _discard_suggestions(self) -> None:
        self._bulk_assignment.discard_suggestions()

    def _max_link_distance_px(self) -> float | None:
        if not self.proximity_filter_checkbox.isChecked():
            return None
        if self.state.pixel_size.plausibility_unresolved:
            return None
        pixel_size = self.state.pixel_size.value
        if pixel_size is None or pixel_size <= 0:
            return None
        return micrometers_to_pixels(
            float(self.proximity_max_distance_um_spin.value()), pixel_size
        )

    def _proximity_assignments_for_current_nuclei(
        self,
    ) -> dict[int, int | None] | None:
        return self._proximity_controller.proximity_assignments_for_current_nuclei()

    def _proximity_diagnostics_for_current_nuclei(
        self,
    ) -> dict[int, ProximityAssignmentDiagnostic] | None:
        """The proximity vote of every cilium, taken again only when its inputs changed.

        A hand link, a cleared link or an orphan mark changes records, not
        masks, yet the count of differing suggestions and the withdrawn
        parents are worked out again after each, and a vote over a large
        image takes tens of milliseconds. The vote is a function of the two
        masks and the distance limit, so it is kept with a digest of
        exactly those and reused while they hold.

        A digest of the mask bytes, not a change notice, decides, so no
        route that changes a mask can leave a stale vote behind. Accepted
        nucleus objects are not digested, so with them the vote is taken
        every time.
        """

        key = self._proximity_vote_key()
        cached = self._proximity_vote_cache
        if key is not None and cached is not None and cached[0] == key:
            return dict(cached[1])
        diagnostics = self._proximity_controller.proximity_diagnostics_for_current_nuclei()
        self._proximity_vote_cache = (
            None if key is None or diagnostics is None else (key, dict(diagnostics))
        )
        return diagnostics

    def _proximity_vote_key(self) -> tuple[object, ...] | None:
        """What the proximity vote depends on, or ``None`` when there is no vote to reuse."""

        layers = self.state.layers
        if layers.mask_layer is None or layers.nucleus_mask_layer is None:
            return None
        if self.state.pixel_size.plausibility_unresolved:
            return None
        if self.state.nucleus_objects:
            # The vote then reads per-object nucleus masks, which have no
            # digest as cheap as the label image's; it is taken every time.
            return None
        return (
            _mask_digest(layers.mask_layer.data),
            _mask_digest(layers.nucleus_mask_layer.data),
            self._max_link_distance_px(),
        )

    def accept_remaining_suggestions(self) -> None:
        """Convert flagged parent-link and orphan suggestions to reviewed decisions."""
        self._bulk_assignment.accept_remaining_suggestions()

    def _mark_remaining_as_orphans(self) -> None:
        self._bulk_assignment.mark_remaining_as_orphans()

    def _center_on_next_parent_review(self) -> None:
        self._review_queue_controller.center_on_next_parent_review()

    def next_unreviewed(self) -> None:
        self._center_on_next_parent_review()

    def _center_and_anchor_cilium(self, cilium_id: int) -> None:
        if self.state.layers.mask_layer is None:
            return
        anchor = cilium_anchor_for_state(self.state, int(cilium_id))
        if anchor is None:
            return
        centroid, seed_yx = anchor
        self.viewer.camera.center = centroid
        self._select_cilium_for_link_review(int(cilium_id), seed_yx=seed_yx)
        self.selection_changed.emit()
        self.pending_cilium_id = int(cilium_id)
        self.pending_nucleus_id = None
        if not self._has_layer_prerequisites():
            self._refresh_status()
            self._refresh_controls()
            return
        if not self._enabled:
            self.enable()
        self._activate_layer(self.state.layers.nucleus_mask_layer)
        self._refresh_status()

    def _base_coordinate_kwargs(self, cilium_id: int) -> dict[str, float]:
        existing = self.state.link.links.get(int(cilium_id))
        if (
            existing is not None
            and existing.assignment_source in REVIEWED_ASSIGNMENT_SOURCES
            and existing.base_row_px is not None
            and existing.base_col_px is not None
        ):
            return {
                "base_row_px": float(existing.base_row_px),
                "base_col_px": float(existing.base_col_px),
            }
        annotation = self.state.basal_body.annotation_for(int(cilium_id))
        if (
            annotation is not None
            and annotation.status == "annotated"
            and annotation.row_px is not None
            and annotation.col_px is not None
        ):
            return {
                "base_row_px": float(annotation.row_px),
                "base_col_px": float(annotation.col_px),
            }
        return {}

    def _select_cilium_for_link_review(
        self, cilium_id: int, *, seed_yx: tuple[int, int] | None = None
    ) -> None:
        self.state.selection.select_cilium_for_review(int(cilium_id), seed_yx=seed_yx)
        if self.state.layers.mask_layer is None:
            return
        set_selected_label(
            self.state.layers.mask_layer,
            int(cilium_id),
        )
        if self.state.layers.nucleus_mask_layer is not None:
            set_selected_label(self.state.layers.nucleus_mask_layer, 0)

    def _clear_link_selection(self) -> None:
        self.state.selection.clear_selection(clear_target=True)
        for layer in (self.state.layers.mask_layer, self.state.layers.nucleus_mask_layer):
            if layer is None:
                continue
            set_selected_label(layer, 0)

    def _select_nucleus_for_link_review(
        self, nucleus_id: int, *, seed_yx: tuple[int, int] | None = None
    ) -> None:
        self.state.selection.select_nucleus_for_review(int(nucleus_id), seed_yx=seed_yx)
        if self.state.layers.mask_layer is not None:
            set_selected_label(self.state.layers.mask_layer, 0)
        if self.state.layers.nucleus_mask_layer is not None:
            set_selected_label(self.state.layers.nucleus_mask_layer, int(nucleus_id))

    # Vectors layer ----------------------------------------------------

    def _refresh_vectors(self) -> None:
        self._vector_overlay_controller.refresh_vectors(
            refresh_vector_layer=self._refresh_vector_layer,
            remove_vectors_layer=self._remove_vectors_layer,
            remove_suggestion_vectors_layer=self._remove_suggestion_vectors_layer,
            remove_suggestion_vector_dash_layer=(
                self._remove_suggestion_vector_dash_layer
            ),
            refresh_suggestion_dash_layer=self._refresh_suggestion_dash_layer,
            apply_vector_layer_tab_visibility=(
                self._apply_vector_layer_tab_visibility
            ),
        )

    def _apply_vector_layer_tab_visibility(self) -> None:
        self._vector_overlay_controller.apply_vector_layer_tab_visibility()

    def _refresh_vector_layer(
        self,
        *,
        layer_attr: str,
        links: dict[int, ParentLink],
        edge_color: tokens.CanvasColor,
        edge_width: float,
        name: str,
    ) -> None:
        self._vector_overlay_controller.refresh_vector_layer(
            layer_attr=layer_attr,
            links=links,
            edge_color=edge_color,
            edge_width=edge_width,
            name=name,
            vector_rows_for_links=self._vector_rows_for_links,
            remove_vector_layer=self._remove_vector_layer,
        )

    def _refresh_suggestion_dash_layer(self, links: dict[int, ParentLink]) -> None:
        self._vector_overlay_controller.refresh_suggestion_dash_layer(
            links,
            vector_rows_for_links=self._vector_rows_for_links,
            remove_suggestion_vector_dash_layer=(
                self._remove_suggestion_vector_dash_layer
            ),
        )

    def _vector_rows_for_links(self, links: dict[int, ParentLink]) -> list[np.ndarray]:
        return self._vector_overlay_controller.vector_rows_for_links(
            links,
            canvas_bounds_yx=self._canvas_bounds_yx,
        )

    def _canvas_bounds_yx(self) -> tuple[int, int] | None:
        return self._vector_overlay_controller.canvas_bounds_yx()

    def _active_estimator(self):
        for estimator in self._base_endpoint_kind.estimators:
            if estimator.estimator_id == self._base_endpoint_estimator_id:
                return estimator
        raise ValueError(f"unknown active estimator {self._base_endpoint_estimator_id!r}")

    def _refresh_estimator_options(self) -> None:
        model = self.estimator_combo.model()
        for index, estimator in enumerate(self._base_endpoint_kind.estimators):
            available = bool(estimator.availability(self.state))
            item = model.item(index)
            if item is not None:
                item.setEnabled(available)
            tooltip = (
                estimator.description
                if available
                else f"{estimator.description} Not available for this image."
            )
            self.estimator_combo.setItemData(index, tooltip, Qt.ToolTipRole)
        current_index = self.estimator_combo.currentIndex()
        if current_index >= 0:
            tooltip = self.estimator_combo.itemData(current_index, Qt.ToolTipRole)
            if isinstance(tooltip, str):
                self.estimator_combo.setToolTip(tooltip)

    def _remove_vectors_layer(self) -> None:
        self._vector_overlay_controller.remove_vectors_layer(self._remove_vector_layer)

    def _remove_suggestion_vectors_layer(self) -> None:
        self._vector_overlay_controller.remove_suggestion_vectors_layer(
            self._remove_vector_layer,
        )

    def _remove_suggestion_vector_dash_layer(self) -> None:
        self._vector_overlay_controller.remove_suggestion_vector_dash_layer()

    def _remove_vector_layer(self, layer_attr: str) -> None:
        self._vector_overlay_controller.remove_vector_layer(layer_attr)

    def _add_overlay_shapes_layer(
        self,
        data,
        *,
        shape_type,
        edge_width,
        edge_color,
        face_color,
        name: str,
        reason: str,
    ):
        return review_id_badges.add_transient_shapes_layer(
            viewer=self.viewer,
            viewer_layer_controller=self.viewer_layer_controller,
            data=data,
            shape_type=shape_type,
            edge_width=edge_width,
            edge_color=edge_color,
            face_color=face_color,
            name=name,
            reason=reason,
        )

    def _remove_overlay_layer(
        self,
        layer,
        *,
        reason: str,
        fallback_name: str | None = None,
    ) -> None:
        review_id_badges.remove_transient_layer(
            viewer=self.viewer,
            viewer_layer_controller=self.viewer_layer_controller,
            layer=layer,
            reason=reason,
            fallback_name=fallback_name,
        )

    # Review ID overlay ------------------------------------------------

    def _refresh_id_overlay(self) -> None:
        self._review_id_overlay_controller.refresh_id_overlay(
            id_overlay_signature=self._id_overlay_signature,
            id_overlay_points_labels_and_states=(
                self._id_overlay_points_labels_and_states
            ),
            refresh_id_text_outline_layer=self._refresh_id_text_outline_layer,
            refresh_id_text_layer=self._refresh_id_text_layer,
            remove_id_overlay_layer=self._remove_id_overlay_layer,
            remove_id_hatch_layer=self._remove_id_hatch_layer,
        )

    def _refresh_id_text_outline_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        *,
        rebuild: bool = False,
    ) -> None:
        self._review_id_overlay_controller.refresh_id_text_outline_layer(
            data=data,
            labels=labels,
            rebuild=rebuild,
        )

    def _refresh_id_text_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        *,
        rebuild: bool = False,
    ) -> None:
        self._review_id_overlay_controller.refresh_id_text_layer(
            data=data,
            labels=labels,
            rebuild=rebuild,
        )

    def _id_overlay_signature(self) -> tuple[object, ...]:
        return self._review_id_overlay_provider().id_overlay_signature()

    def _review_id_overlay_provider(
        self,
        *,
        cilium_centroids: dict[int, np.ndarray] | None = None,
        nucleus_centroids: dict[int, np.ndarray] | None = None,
    ) -> LinkReviewIdOverlayProvider:
        if cilium_centroids is None:
            cilium_centroids = self._cached_centroids("cilium")
        if nucleus_centroids is None:
            nucleus_centroids = self._cached_centroids("nucleus")
        cilium_ids = tuple(self._cilium_ids())
        cilium_id_set = set(cilium_ids)
        cilium_centroids = {
            int(cilium_id): centroid
            for cilium_id, centroid in cilium_centroids.items()
            if int(cilium_id) in cilium_id_set
        }
        marker_ids = (
            cilium_display_marker(self.state)[0],
            NUCLEUS_RUNNER_BINDING.required_marker_id,
        )
        return LinkReviewIdOverlayProvider(
            cilium_layer=self.state.layers.mask_layer,
            nucleus_layer=self.state.layers.nucleus_mask_layer,
            cilium_ids=cilium_ids,
            nucleus_ids=self._nucleus_ids(),
            parent_links=self.state.link.links,
            marker_ids=marker_ids,
            marker_color_signature=review_id_badges.marker_color_signature(
                marker_ids,
                load_preferences=self._load_preferences,
            ),
            cilium_centroids=cilium_centroids,
            nucleus_centroids=nucleus_centroids,
            cilium_review_states={
                cilium_id: self._link_review_state(cilium_id)
                for cilium_id in self._cilium_ids()
            },
        )

    def _id_overlay_points_labels_and_states(
        self,
    ) -> tuple[
        list[np.ndarray],
        list[str],
        list[str],
        list[str],
        list[str],
    ]:
        return self._review_id_overlay_provider().overlay_points_labels_and_states()

    def _parent_review_display_map(
        self,
        *,
        cilium_centroids: dict[int, np.ndarray] | None = None,
        nucleus_centroids: dict[int, np.ndarray] | None = None,
    ) -> dict[tuple[str, int], tuple[str, str]]:
        if cilium_centroids is None:
            cilium_centroids = self._cached_centroids("cilium")
        if nucleus_centroids is None:
            nucleus_centroids = self._cached_centroids("nucleus")
        return self._review_id_overlay_provider(
            cilium_centroids=cilium_centroids,
            nucleus_centroids=nucleus_centroids,
        ).parent_review_display_map()

    def _review_handle_text(self, role: str, mask_id: int) -> str | None:
        """Badge handle the canvas paints for this object, or None if absent.

        Single source of truth for every parent-review label the annotator
        acts through: the selection status, the current-selection row, the
        pending prompts, and the review-queue rows. Routing each of them
        through this resolver guarantees the click always reports the number
        painted on the badge, even after a re-prediction renumbers the
        handles. ``mask_id`` is the static export id (``cilium_id`` /
        ``nucleus_id``); the returned text is the screen-only review handle.
        """
        return self._review_id_overlay_provider().review_handle_text(role, mask_id)

    def _review_handle_words(self, role: str, mask_id: int) -> str:
        """The dock's name for an object: its badge number in words.

        ``cilium 7`` for the cilium whose badge reads ``C7`` or ``OC7``; an
        object with no badge is named by its mask id.
        """
        handle = self._review_handle_text(role, mask_id)
        if handle is None:
            return f"{role} {int(mask_id)}"
        return handle_in_words(handle)

    def _remove_id_overlay_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_overlay_layer()

    def _remove_id_text_outline_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_text_outline_layer()

    def _remove_id_text_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_text_layer()

    def _remove_id_hatch_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_hatch_layer()

    # napari event wiring ---------------------------------------------

    def _connect_layer_events(self) -> None:
        connect_viewer_layer_removed(self.viewer, self._on_layer_removed)

    def _on_layer_removed(self, event) -> None:
        removed_layer = getattr(event, "value", None)
        if removed_layer is None:
            return
        if same_layer(removed_layer, self._id_overlay_removal_layer):
            return
        if layer_removal_cancelled_by_widget(self.viewer, removed_layer):
            return
        if any(same_layer(removed_layer, layer) for layer in self._id_overlay_source_layers):
            self._remove_id_overlay_layer()
        self.clear_history_for_layer(removed_layer)
        handled = False
        mask_layer_removed = False
        bindings = self._canvas_bindings
        cilium_layer_removed = same_layer(removed_layer, self.state.layers.mask_layer) or (
            self.state.layers.mask_layer is None
            and bindings.cilium_callback_targets(removed_layer)
        )
        nucleus_layer_removed = same_layer(
            removed_layer, self.state.layers.nucleus_mask_layer
        ) or (
            self.state.layers.nucleus_mask_layer is None
            and bindings.nucleus_callback_targets(removed_layer)
        )
        if cilium_layer_removed:
            self._cilium_mask_events.disconnect()
        if nucleus_layer_removed:
            self._nucleus_paint_events.disconnect()
        if cilium_layer_removed or nucleus_layer_removed:
            # Links name ids in both masks, so losing either mask voids them.
            self.state.layers.forget_if_matches(
                removed_layer,
                equality_fn=same_layer,
            )
            self.pending_cilium_id = None
            self.pending_nucleus_id = None
            self.state.link.clear()
            self._remove_id_overlay_layer()
            self._history.clear()
            handled = True
            mask_layer_removed = True
        if bindings.cilium_callback_targets(
            removed_layer
        ) or bindings.nucleus_callback_targets(removed_layer):
            self._unbind_napari_callbacks()
            handled = True
        if same_layer(removed_layer, self.vectors_layer):
            self.vectors_layer = None
            handled = True
        if same_layer(removed_layer, self.suggestion_vectors_layer):
            self.suggestion_vectors_layer = None
            handled = True
        if same_layer(removed_layer, self.suggestion_vector_dash_layer):
            self.suggestion_vector_dash_layer = None
            handled = True
        if same_layer(removed_layer, self.id_overlay_layer):
            self.id_overlay_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_text_outline_layer):
            self.id_text_outline_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_text_layer):
            self.id_text_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_hatch_layer):
            self.id_hatch_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if not handled:
            return
        self.refresh_controls()
        # A person deleting a mask layer voids the links, which is a change
        # to report. Two removals are not: this section taking down its own
        # overlay layers (no link changed), and the loader retiring the
        # layers of the image being replaced (the links belong to the image
        # that is leaving, and reporting them as edited would start a save
        # of the image that is arriving).
        if mask_layer_removed and not sample_layer_retirement_active_for_viewer(
            self.viewer
        ):
            self._emit_user_link_changed()

    def _bind_napari_callbacks(self) -> None:
        self._canvas_bindings.bind()

    def _activate_layer(self, layer) -> None:
        if layer is None:
            return
        if getattr(getattr(self.viewer, "layers", None), "selection", None) is not None:
            set_active_layer(self.viewer, layer)
        set_layer_mode(layer, "pick")

    def _unbind_napari_callbacks(self) -> None:
        self._canvas_bindings.unbind()

    def _make_click_adapter(self, inner: Callable[[int, int], None]) -> Callable:
        return self._canvas_bindings.make_click_adapter(inner)

    def _annotator_text(self) -> str:
        return self._get_annotator().strip()

    def _annotator_error_message(self, *, action: str) -> str | None:
        annotator = self._annotator_text()
        if not annotator:
            return annotator_identity_instruction(action)
        problem = annotator_identity_problem(annotator)
        if problem is not None:
            return problem
        return None

    def _viewer_has_layer(self, layer) -> bool:
        return layer is not None

    def _callbacks_need_rebind(self) -> bool:
        return self._canvas_bindings.callbacks_need_rebind()
