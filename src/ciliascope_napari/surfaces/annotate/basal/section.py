"""Basal-body review section of the dock widget.

The section records one ``BasalBodyAnnotation`` per cilium: a point the
annotator places, a "not visible" decision, or a machine point awaiting
review (a centrosome-channel suggestion, or a base point a cilium model
predicted). The status values and their meaning are defined by
``BasalBodyAnnotation`` in ``ciliascope.contracts``.

Basal-body annotation is optional and open on every image whatever its
stains: a person's records are their own attestation. A point is placed on
the centrosome image where the image has a centrosome stain, and on the
cilium mask otherwise, where a click at the end of a cilium marks its base.
The automatic suggestion runs only where a basal-body recipe is registered
for the image's stain (pericentrin); elsewhere Suggest points stays disabled,
with a note saying why, and every point is placed by hand. The section is
visible but disabled, with a tooltip saying why, only when no image is loaded,
its channel roles conflict, or its per-image setting turns basal bodies off.

Basal-body annotation is optional: saving and finalizing never wait on it,
whether an image has no basal-body record, a record for every cilium, or
records for some cilia only.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
from qtpy.QtCore import QThread, Signal
from qtpy.QtWidgets import (
    QGroupBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.basal_body_recipes import (
    BASAL_BODY_RECIPES,
    BasalBodyRecipe,
    basal_body_image_channel,
)
from ciliascope.contracts.channels import SpecOverrides
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    REVIEWED_ASSIGNMENT_SOURCES,
    BasalBodyAnnotation,
)
from ciliascope.data.label_geometry import (
    farthest_label_pixel_to_point,
    representative_object_pixel,
)
from ciliascope.inference.postprocess.basal_body_suggestion import (
    BASAL_BODY_SUGGESTION_RECIPE_ID,
)
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    style_control_group,
)
from ciliascope_napari.shared.interaction.click_resolution import is_click_on_or_near_cilium
from ciliascope_napari.shared.interaction.constants import (
    BASAL_PLACEMENT_VALIDATION_RADIUS_PX,
)
from ciliascope_napari.shared.layers.layer_helpers import (
    connect_viewer_layer_removed,
    default_clock,
    is_labels_layer,
    layer_removal_cancelled_by_widget,
    module_available,
    sample_layer_retirement_active_for_viewer,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_selected_label,
)
from ciliascope_napari.shared.overlays import overlay_contrast as overlay_contrast
from ciliascope_napari.shared.overlays import review_id_badges
from ciliascope_napari.shared.overlays.cilium_mask_identity import (
    cilium_anchor_for_state,
    cilium_ids_for_state,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.surfaces.annotate.basal import presentation_state as basal_body_state
from ciliascope_napari.surfaces.annotate.basal.control_state import (
    CENTROSOME_CHANNEL_NOT_OPEN,
    BasalControlInputs,
    basal_control_presentation_for,
    missing_cilium_schema_text,
)
from ciliascope_napari.surfaces.annotate.basal.decisions import (
    BasalDecisionController,
    BasalDecisionPorts,
)
from ciliascope_napari.surfaces.annotate.basal.history import (
    BasalBodyHistory,
    _BasalBodySnapshot,
)
from ciliascope_napari.surfaces.annotate.basal.placement_controller import (
    BasalPlacementController,
    BasalPlacementMode,
)
from ciliascope_napari.surfaces.annotate.basal.points_layer import (
    BASAL_POINTS_LAYER_NAMES,
    BasalPointsLayerController,
)
from ciliascope.inference.base_side_result import predicted_point_sources
from ciliascope_napari.surfaces.annotate.basal.presentation_state import (
    id_label_anchors,
    is_model_predicted_record,
    model_points_sentence,
    placing_model_name,
    predicted_point_wording,
    BasalBodyState,
    BasalReviewIdOverlayProvider,
    BasalStatusLine,
    basal_coverage_summary_for,
    basal_status_line_for,
    basal_review_title_note,
    present_basal_open_queue_summary,
    present_basal_short_coverage_summary,
)
from ciliascope_napari.surfaces.annotate.basal.review_halo_overlay import (
    BASAL_REVIEW_HALO_LAYER_NAMES,
    BasalReviewHaloOverlayController,
)
from ciliascope_napari.surfaces.annotate.basal.review_id_overlay import (
    BASAL_REVIEW_ID_OVERLAY_LAYER_NAMES,
    BasalReviewIdOverlayController,
)
from ciliascope_napari.surfaces.annotate.basal.review_queue import BasalReviewQueueController
from ciliascope.linking.basal_suggestion_acceptance import (
    reviewed_parent_link_with_base,
)
from ciliascope_napari.surfaces.annotate.basal.suggestion_run import (
    BasalSuggestionRunController,
    BasalSuggestionRunPorts,
)
from ciliascope_napari.surfaces.annotate.basal.widgets import (
    BasalReviewActionsGroup as _BasalReviewActionsGroup,
)
from ciliascope_napari.surfaces.annotate.basal.widgets import (
    BasalReviewQueueAdapter as _BasalReviewQueueAdapter,
)
from ciliascope_napari.surfaces.annotate.basal.widgets import (
    BasalReviewQueueGroup as _BasalReviewQueueGroup,
)
from ciliascope_napari.surfaces.annotate.basal.widgets import (
    BasalReviewStatusGroup as _BasalReviewStatusGroup,
)
from ciliascope_napari.surfaces.annotate.basal.widgets import (
    BasalSuggestionControlsGroup as _BasalSuggestionControlsGroup,
)
from ciliascope.preferences.annotator_copy import (
    annotator_identity_instruction,
    annotator_identity_problem,
)
from ciliascope_napari.shared.review.control_state import WidgetControlState

_BASAL_REVIEW_FILTERS = ("unreviewed", "predicted", "all")


def _apply_control_state(control, state: WidgetControlState) -> None:
    """Set a control's enabled state, visibility and tooltip from ``state``.

    ``visible=None`` means the policy does not govern the control's
    visibility, so it is left alone.
    """

    control.setEnabled(state.enabled)
    if state.visible is not None:
        control.setVisible(bool(state.visible))
    control.setToolTip(state.tooltip)


_NO_SAMPLE_TOOLTIP = "Open an image first."
_NO_CHANNELS_TOOLTIP = (
    "Name this image's channel markers on the Load images tab before annotating "
    "basal bodies."
)
_BASAL_BODIES_TURNED_OFF_TOOLTIP = (
    "Basal bodies are turned off for this image on the Load images tab › Details › "
    "Per-image overrides."
)
_ROLE_CONFLICT_TOOLTIP = (
    "Resolve the channel-role conflict on the Load images tab before annotating basal bodies."
)
_MISSING_CILIUM_MASK_TEXT = "Find or draw cilia first."


def _record_status_label(record: BasalBodyAnnotation | None) -> str:
    return basal_body_state.record_status_label(record)


def next_basal_action_for(state: BasalBodyState) -> str:
    """Return the accepted next-action copy for a Masks › Basal bodies state."""

    return basal_body_state.next_basal_action_for(state)


def _selected_cilium_text(
    *,
    cilium_id: int | None,
    record: BasalBodyAnnotation | None,
    has_prerequisites: bool,
) -> str:
    if not has_prerequisites:
        return "Selected cilium: unavailable"
    if cilium_id is None:
        return "Selected cilium: none"
    return f"Selected cilium: {cilium_id} ({_record_status_label(record)})"

def _basal_status_line_for(
    *,
    cilium_id: int | None,
    record: BasalBodyAnnotation | None,
    has_prerequisites: bool,
) -> BasalStatusLine:
    status_line = basal_status_line_for(
        cilium_id=cilium_id,
        record=record,
        has_prerequisites=has_prerequisites,
    )
    if status_line.cilium_id_text == "-":
        return BasalStatusLine(
            state=status_line.state,
            cilium_id_text="",
            decision_text="",
            next_action_text=status_line.next_action_text,
            headline=status_line.headline,
        )
    return status_line


def _valid_pixel_size_um(value: float | None) -> bool:
    if value is None:
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(numeric) and numeric > 0.0


def _plural(count: int, singular: str) -> str:
    if singular == "cilium":
        return "cilium" if count == 1 else "cilia"
    return singular if count == 1 else f"{singular}s"


class BasalBodySection(QWidget):
    """Per-cilium basal-body truth annotation tied to the cilium label layer."""

    annotation_changed = Signal()
    edit_recorded = Signal()
    selection_changed = Signal()
    predict_requested = Signal()
    # The review counts in the short form the folded group title shows;
    # the dock puts it on the Basal bodies title.
    review_title_note_changed = Signal(str)

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        get_annotator: Callable[[], str],
        theme_broker=None,
        sample_loader_section=None,
        load_preferences: Callable[[], UserPreferences],
        clock: Callable[[], str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self._get_annotator = get_annotator
        self._theme_broker = theme_broker
        self._load_preferences = load_preferences
        # Loader back-reference distinguishes a same-channel marker conflict
        # from a missing recipe-bound channel: both clear
        # ``state.channels``, but only the conflict carries two marker
        # rows pointing at the same channel.
        # Without this, the section would tell the user to assign a
        # channel they have already assigned (just contested).
        self._sample_loader_section = sample_loader_section
        self.viewer_layer_controller = None
        self._clock = clock or default_clock
        self._enabled = False
        self._history = BasalBodyHistory()
        self.placement_controller = BasalPlacementController(self)
        self.points_layer = None
        self.suggested_points_layer = None
        self.review_halo_layer = None
        self.id_overlay_layer = None
        self.id_overlay_text_outline_layer = None
        self.id_overlay_light_text_layer = None
        self.id_hatch_layer = None
        self._basal_tab_active = False
        # Bulk "Mark remaining not visible" is gated on the predictor having
        # had a chance: it stays disabled until a basal suggestion pass has
        # completed for this sample (or the loaded package already carries
        # basal records), so the annotator cannot sweep every cilium absent
        # before the predictor runs.
        self._basal_suggestion_pass_ran = False
        # Placing models' display names by profile id; profiles do not change
        # name while the dock is open, so each is looked up once.
        self._basal_review_filter = "unreviewed"
        self._refresh_coalescing_depth = 0
        self._refresh_pending = False
        self._click_callback: tuple[object, Callable] | None = None
        self._selection_click_handler: Callable[[object, int, int], None] | None = None
        self._cilium_centroid_cache: tuple[int, dict[int, np.ndarray]] = (0, {})
        self._cilium_label_seed_cache: tuple[int, dict[int, tuple[int, int]]] = (
            0,
            {},
        )
        self._review_halo_cache_signature: tuple[object, ...] | None = None
        self._review_halo_cache: (
            tuple[list[np.ndarray], list[tokens.CanvasColor], list[float]] | None
        ) = None
        self._id_overlay_cache_signature: tuple[object, ...] | None = None
        self._review_halo_overlay_controller = BasalReviewHaloOverlayController(
            viewer=self.viewer,
            state=self.state,
            viewer_layer_controller_getter=lambda: self.viewer_layer_controller,
            basal_tab_active_getter=lambda: self._basal_tab_active,
            review_halo_layer_getter=lambda: self.review_halo_layer,
            review_halo_layer_setter=lambda value: setattr(
                self,
                "review_halo_layer",
                value,
            ),
            cache_signature_getter=lambda: self._review_halo_cache_signature,
            cache_signature_setter=lambda value: setattr(
                self,
                "_review_halo_cache_signature",
                value,
            ),
            cache_getter=lambda: self._review_halo_cache,
            cache_setter=lambda value: setattr(self, "_review_halo_cache", value),
            cilium_label_seed_cache_getter=lambda: self._cilium_label_seed_cache,
            cilium_label_seed_cache_setter=lambda value: setattr(
                self,
                "_cilium_label_seed_cache",
                value,
            ),
            basal_review_state=lambda cilium_id: self._basal_review_state(cilium_id),
            remove_overlay_layer=lambda layer, reason: self._remove_overlay_layer(
                layer,
                reason=reason,
            ),
        )
        self._review_id_overlay_controller = BasalReviewIdOverlayController(
            viewer=self.viewer,
            state=self.state,
            viewer_layer_controller_getter=lambda: self.viewer_layer_controller,
            basal_tab_active_getter=lambda: self._basal_tab_active,
            id_overlay_cache_signature_getter=(
                lambda: self._id_overlay_cache_signature
            ),
            id_overlay_cache_signature_setter=(
                lambda value: setattr(self, "_id_overlay_cache_signature", value)
            ),
            cilium_centroid_cache_getter=lambda: self._cilium_centroid_cache,
            cilium_centroid_cache_setter=(
                lambda value: setattr(self, "_cilium_centroid_cache", value)
            ),
            id_overlay_layer_getter=lambda: self.id_overlay_layer,
            id_overlay_layer_setter=lambda value: setattr(
                self,
                "id_overlay_layer",
                value,
            ),
            outline_layer_getter=lambda: self.id_overlay_text_outline_layer,
            outline_layer_setter=lambda value: setattr(
                self,
                "id_overlay_text_outline_layer",
                value,
            ),
            light_text_layer_getter=lambda: self.id_overlay_light_text_layer,
            light_text_layer_setter=lambda value: setattr(
                self,
                "id_overlay_light_text_layer",
                value,
            ),
            hatch_layer_getter=lambda: self.id_hatch_layer,
            hatch_layer_setter=lambda value: setattr(self, "id_hatch_layer", value),
            remove_overlay_layer=lambda layer, reason: self._remove_overlay_layer(
                layer,
                reason=reason,
            ),
            remove_outline_layer=lambda: self._remove_id_text_outline_layer(),
            remove_light_text_layer=lambda: self._remove_id_light_text_layer(),
            remove_hatch_layer=lambda: self._remove_id_hatch_layer(),
            review_id_overlay_provider=lambda cilium_centroids: (
                self._review_id_overlay_provider(
                    cilium_centroids=cilium_centroids,
                )
            ),
            cached_cilium_centroids=lambda: self._cached_cilium_centroids(),
            label_centroids_func=lambda data: id_label_anchors(data),
            overlay_contrast_for_marker=self._overlay_contrast_for_marker,
            marker_color_signature=(
                lambda marker_id: review_id_badges.single_marker_color_signature(
                    marker_id,
                    load_preferences=self._load_preferences,
                )
            ),
        )
        self._points_layer_controller = BasalPointsLayerController(
            viewer=self.viewer,
            state=self.state,
            viewer_layer_controller_getter=lambda: self.viewer_layer_controller,
            points_layer_getter=lambda: self.points_layer,
            points_layer_setter=lambda value: setattr(self, "points_layer", value),
            suggested_points_layer_getter=lambda: self.suggested_points_layer,
            suggested_points_layer_setter=lambda value: setattr(
                self,
                "suggested_points_layer",
                value,
            ),
            resolved_basal_body_marker_id=lambda: self._resolved_basal_body_marker_id(),
            overlay_contrast_for_marker=lambda marker_id: (
                self._overlay_contrast_for_marker(marker_id)
            ),
        )
        # The last result or refusal of an action (a click off the cilium, a
        # bulk accept, a finished suggestion run). It stays on the status
        # line while review is open, until the next placement replaces it
        # or the basal-body records it was said about change (a deleted
        # cilium takes its record with it, and "Accepted 27 suggestions."
        # is no longer what the image holds).
        self._result_text = ""
        self._result_records: dict[int, object] = {}
        self._build_ui()
        self._suggestion_run_controller = BasalSuggestionRunController(
            BasalSuggestionRunPorts(
                parent=self,
                set_status_text=self._show_result,
                suggest_button=self.suggest_basal_body_button,
                state=self.state,
                recipe_id=BASAL_BODY_SUGGESTION_RECIPE_ID,
                clock=lambda: self._clock(),
                suggestion_blocker=lambda: self._suggestion_blocker(),
                basal_body_image_layer=lambda: self._basal_body_image_layer(),
                basal_body_recipe=lambda: self._basal_body_recipe(),
                max_distance_um=lambda: float(self.max_distance_um_spin.value()),
                dilation_radius_px=lambda: int(self.dilation_radius_px_spin.value()),
                refresh_controls=lambda: self._refresh_controls(),
                refresh_status=lambda: self._refresh_status(),
                refresh_points_layer=lambda: self._refresh_points_layer(),
                record_run_annotation_change=(
                    lambda cilium_id, previous: self._record_run_annotation_change(
                        cilium_id, previous
                    )
                ),
                clear_run_snapshot=lambda: self._history.clear_run_snapshot(),
                mark_pass_complete=lambda: self._mark_basal_suggestion_pass_complete(),
                annotation_changed=self.annotation_changed,
            )
        )
        self._review_queue_controller = BasalReviewQueueController(
            state=self.state,
            review_queue_adapter_getter=(
                lambda: getattr(self, "_review_queue_adapter", None)
            ),
            review_filter_getter=lambda: self._basal_review_filter,
            review_filter_setter=(
                lambda value: setattr(self, "_basal_review_filter", value)
            ),
            refresh_status=self._refresh_status,
            selected_cilium_id=self._selected_cilium_id,
            center_and_select_cilium=self._center_and_select_cilium,
        )
        self._decision_controller = BasalDecisionController(
            BasalDecisionPorts(
                state=self.state,
                capture_snapshot=lambda: self._history.capture(self.state),
                record_snapshot=self._record_snapshot,
                refresh_points_layer=self._refresh_points_layer,
                refresh_status=self._refresh_status,
                refresh_controls=self._refresh_controls,
                set_status_text=self._show_result,
                emit_annotation_changed=self.annotation_changed.emit,
                has_prerequisites=self._has_prerequisites,
                selected_cilium_id=self._selected_cilium_id,
                annotator_error_message=self._annotator_error_message,
                disable_internal=self._disable_internal,
                set_reviewed_parent_link_base=self._set_reviewed_parent_link_base,
                clear_parent_link_base=self._clear_parent_link_base,
                parent_links=lambda: self.state.link.links,
                apply_package_reopen=self.state.link.apply_package_reopen,
            )
        )
        self.placement_controller.mode_changed.connect(self._on_placement_mode_changed)
        # Register the selection listener through a weak bound-method
        # reference so the registry's strong-ref list does not pin this
        # section alive after its Python refs go to zero. Without this,
        # ``selection._selected_ids_listeners`` -> bound method -> section
        # forms a refcycle that gc.collect must break, and shiboken's
        # traversal of the half-collected Qt graph segfaults under Linux
        # PySide6 during pytest teardown.
        self._selection_listener_ref = weakref.WeakMethod(
            self._on_selected_ids_changed
        )

        def _selection_listener(
            selected_ids: tuple[int, ...],
            _ref: weakref.WeakMethod = self._selection_listener_ref,
        ) -> None:
            callback = _ref()
            if callback is not None:
                callback(selected_ids)

        self._selection_listener = _selection_listener
        self.state.add_selected_ids_listener(_selection_listener)
        self._connect_layer_events()
        self.refresh_controls()
        self._refresh_status()

    # UI construction --------------------------------------------------

    def _build_ui(self) -> None:
        # The dock hosts this section inside its own "Basal bodies" box, so
        # the body is a plain container with no title or border of its own.
        group = QWidget(self)
        group.setObjectName("CiliaSCOPEBasalReviewBody")
        self._group = group
        layout = QVBoxLayout(group)
        layout.setContentsMargins(0, 0, 0, 0)

        suggestion_controls = _BasalSuggestionControlsGroup(
            on_options_changed=self._refresh_controls,
            on_suggest_clicked=self.suggest_basal_bodies,
            on_discard_suggestions=self.discard_suggestions,
            on_accept_remaining_clicked=self.accept_remaining_suggestions,
            on_mark_remaining_not_visible_clicked=self.mark_all_unassigned_not_visible,
        )
        self._suggestion_controls_group = suggestion_controls
        self.recipe_options_group = suggestion_controls.recipe_options_group
        self.options_form = suggestion_controls.options_form
        self.max_distance_um_spin = suggestion_controls.max_distance_um_spin
        self.dilation_radius_px_spin = suggestion_controls.dilation_radius_px_spin
        self.suggest_basal_body_button = suggestion_controls.suggest_basal_body_button
        self.discard_suggestions_button = suggestion_controls.discard_suggestions_button
        self.accept_remaining_button = suggestion_controls.accept_remaining_button
        self.mark_all_unassigned_button = suggestion_controls.mark_all_unassigned_button
        self.suggestion_actions_widget = suggestion_controls.suggestion_actions_widget

        review_actions = _BasalReviewActionsGroup(
            on_place_clicked=self._on_place_clicked,
            on_clear_all_clicked=self._clear_all_annotations,
            on_mark_absent_clicked=self.mark_not_visible,
            on_accept_suggestion_clicked=self.accept_selected_suggestion,
            on_clear_selected_clicked=self.clear_selected,
            on_next_unreviewed_clicked=self.next_unreviewed,
        )
        self._review_actions_group = review_actions
        self.enable_button = review_actions.enable_button
        self.place_button = review_actions.place_button
        self.clear_all_button = review_actions.clear_all_button
        self.selected_cilium_label = review_actions.selected_cilium_label

        review_status = _BasalReviewStatusGroup()
        self._review_status_group = review_status
        self.review_summary_label = review_status.review_summary_label

        # Structured selected-cilium status row, populated by
        # ``_refresh_selected_cilium_status_row``: the cilium's id, its
        # basal-body state and the point's coordinates when it has one.
        self.selected_cilium_status_row = review_actions.selected_cilium_status_row
        self.selected_cilium_status_label = review_actions.selected_cilium_status_label
        # The selected cilium id and the current decision are the
        # primary scientific context for every review action below.
        # Style them at the section-header rank so the annotator reads
        # "which cilium, in what state" before they reach for an action.
        self._apply_selected_cilium_status_style()
        if self._theme_broker is not None:
            self._theme_broker.theme_changed.connect(
                lambda _theme: self._apply_selected_cilium_status_style()
            )
        self.base_tip_preview_label = review_actions.base_tip_preview_label
        self.action_bar_widget = review_actions.action_bar_widget
        self.not_visible_button = review_actions.not_visible_button
        self.accept_suggestion_button = review_actions.accept_suggestion_button
        self.clear_selected_button = review_actions.clear_selected_button
        self.show_next_unreviewed_button = review_actions.show_next_unreviewed_button

        self.status_label = review_status.status_label

        # Review status, then the review queue, then per-item review
        # actions, then batch actions, then the destructive reset.
        layout.addWidget(self.review_summary_label)
        # The review queue is user-resizable through a drag handle at its
        # bottom, so it takes no layout stretch: its height is the
        # annotator's to set.
        layout.addWidget(self._build_review_list_group())
        layout.addWidget(self.selected_cilium_status_row)
        layout.addWidget(self.base_tip_preview_label)
        layout.addWidget(self.show_next_unreviewed_button)
        layout.addWidget(self.action_bar_widget)
        layout.addWidget(self._build_batch_actions_group())
        layout.addWidget(self.clear_all_button)
        layout.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        predict_button = set_button_role(QPushButton("Open Find objects", self), "primary")
        # The CTA navigates rather than runs prediction here. The banner shows
        # when there is no cilium mask to review against, so it routes to
        # where cilia are found or drawn (Find objects, or the mask tools in
        # Masks), not to a basal-body suggestion, which runs from this
        # section once cilia exist.
        predict_button.clicked.connect(self.predict_requested.emit)
        # One line and the button that goes to where cilia are found.
        self.empty_state_banner = EmptyStateBanner(
            "No cilia to review",
            "",
            (predict_button,),
            parent=self,
        )
        self.empty_state_banner.reason_label.setVisible(False)
        outer.addWidget(self.empty_state_banner)
        outer.addWidget(group)

    def _apply_selected_cilium_status_style(self) -> None:
        color = (
            self._theme_broker.colors.foreground
            if self._theme_broker is not None
            else tokens.section_header_text
        )
        self.selected_cilium_status_label.setStyleSheet(
            f"QLabel {{ color: {color};"
            f" font-weight: {tokens.section_header_font_weight};"
            f" font-size: {tokens.section_header_font_size_px}px; }}"
        )

    def _build_review_list_group(self) -> QWidget:
        group = _BasalReviewQueueGroup(
            active_filter=self._basal_review_filter,
            on_filter_clicked=self._on_review_filter_clicked,
            on_sort_changed=self._on_review_sort_changed,
            on_table_cell_clicked=self._on_review_table_cell_clicked,
            parent=self,
        )
        self._review_queue_group = group
        self._review_queue_adapter = _BasalReviewQueueAdapter(group)
        self.review_queue_summary_label = group.review_queue_summary_label
        self.review_list_group = group.review_list_group
        self.review_filter_group = group.review_filter_group
        self.review_filter_buttons = group.review_filter_buttons
        self.review_sort_combo = group.review_sort_combo
        self.review_table = group.review_table
        return group

    def _build_batch_actions_group(self) -> QGroupBox:
        # Mirror the "Batch actions" group of Parent links: the suggestion-tier
        # actions (repredict, discard, accept all, mark remaining
        # not-visible) cluster in one titled box above the collapsible
        # suggestion parameters.
        group = style_control_group(QGroupBox("Batch actions", self))
        self._batch_actions_group = group
        column = QVBoxLayout(group)
        column.setSpacing(2)
        column.addWidget(self.suggestion_actions_widget)
        column.addWidget(self.recipe_options_group)
        return group

    # Public lifecycle -------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def is_place_mode_active(self) -> bool:
        return self.placement_controller.current_mode is BasalPlacementMode.PLACING

    def set_basal_tab_active(self, active: bool) -> None:
        self._basal_tab_active = bool(active)
        self._refresh_review_halos()
        self._refresh_id_overlay()
        self._refresh_review_table()

    def invalidate_overlay_cache(self) -> None:
        self._cilium_centroid_cache = (0, {})
        self._cilium_label_seed_cache = (0, {})
        self._review_halo_cache_signature = None
        self._review_halo_cache = None
        self._id_overlay_cache_signature = None

    def on_sample_loaded(self) -> None:
        """Reset section state when a fresh sample loads.

        The sample loader clears `state.basal_body` before
        emitting the `sample_loaded` signal, and the package-reload
        path populates the dict and then calls `rehydrate_from_state`
        instead. The in-section clear here is defensive belt-and-braces
        that mirrors `LinkingSection.on_sample_loaded`; it means an
        upstream loader bug that forgets to clear cannot leak
        annotations from the previous sample into this one.
        """
        self.cancel_basal_body_run(discard_results=True)
        self.clear_history()
        self.invalidate_overlay_cache()
        self._disable_internal(reason="sample_load")
        self._basal_suggestion_pass_ran = False
        self.state.basal_body.clear()
        self._remove_points_layer()
        self._remove_review_halo_layer()
        self._remove_id_overlay_layer()
        # The removals above are guarded on the section's cached layer
        # references. A napari ``removed`` event during finalize or a
        # workspace switch can null one of those references while the
        # overlay layer is still in the viewer, so the guard skips a live
        # layer and it leaks into the next loaded sample. Sweep the viewer
        # by the overlays' stable names as a backstop that does not depend
        # on a reference that may have gone stale.
        self._remove_stale_basal_overlay_layers()
        self._refresh_status()

    def _remove_stale_basal_overlay_layers(self) -> None:
        """Remove any basal overlay layer still present in the viewer.

        Viewer-anchored backstop to the reference-guarded teardown in
        :meth:`on_sample_loaded`. Matches on the overlays' stable layer
        names (the points, review-halo, and review-ID overlay sets) so a
        basal overlay cannot survive a sample transition when the
        section's cached reference to it was nulled out from under the
        guard.
        """

        layers = getattr(self.viewer, "layers", None)
        if layers is None:
            return
        overlay_names = (
            *BASAL_POINTS_LAYER_NAMES,
            *BASAL_REVIEW_HALO_LAYER_NAMES,
            *BASAL_REVIEW_ID_OVERLAY_LAYER_NAMES,
        )
        stale = [
            layer
            for layer in list(layers)
            if getattr(layer, "name", None) in overlay_names
        ]
        for layer in stale:
            self._remove_overlay_layer(
                layer,
                reason="sample transition stale basal overlay sweep",
                fallback_name=getattr(layer, "name", None),
            )

    def rehydrate_from_state(self) -> None:
        """Rebuild the points layer from the current state without clearing."""
        self.cancel_basal_body_run(discard_results=True)
        self.clear_history()
        # A reopened package that already carries basal records was reviewed
        # with the predictor in play, so the bulk not-visible sweep is a
        # legitimate finishing step here even without a fresh prediction run.
        if self.state.basal_body.annotations:
            self._basal_suggestion_pass_ran = True
        self._note_model_points()
        self.invalidate_overlay_cache()
        self.refresh_controls()

    @contextmanager
    def coalesce_refreshes(self) -> Iterator[None]:
        """Render the basal-body surface once after a compound state load."""

        self._refresh_coalescing_depth += 1
        try:
            yield
        finally:
            self._refresh_coalescing_depth -= 1
            if self._refresh_coalescing_depth == 0 and self._refresh_pending:
                self._refresh_pending = False
                self.refresh_controls()

    def on_run_applied(self) -> None:
        """Refresh after an inference result may have replaced mask data."""
        if self.placement_controller.current_mode is BasalPlacementMode.PLACING:
            self._disable_internal(reason="mask_replaced")
        # A run whose model predicted base points has had its chance to
        # place them, as a suggestion pass has, so the remaining cilia may
        # be marked not visible.
        if self._note_model_points():
            self._basal_suggestion_pass_ran = True
        self.invalidate_overlay_cache()
        self.refresh_controls()

    def record_model_base_points(self, before: object) -> Callable[[Iterable[int]], None]:
        """Record the undo step for base points a run placed while creating the mask.

        ``before`` is the registry's full snapshot from just before the run
        wrote its points. A run that replaced a mask layer folds its points
        into that layer's undo step instead; this covers the first run on an
        image, which created the layer and so has no such step. The step also
        stands for the parent links proposed right after the run, so one
        Undo gives back the image's records as they were before it. Returns
        the function that names the cilia whose link record that proposal
        changed, once it has run; only those links are given back with the
        step.
        """

        snapshot = _BasalBodySnapshot(
            basal_full_snapshot_token=before,
            link_full_snapshot_token=self.state.link.record_full_snapshot(),
            cilium_layer=self.state.layers.mask_layer,
        )
        self._record_snapshot(snapshot)
        return lambda cilium_ids: snapshot.links_proposed_after.update(
            int(cilium_id) for cilium_id in cilium_ids
        )

    def refresh_controls(self) -> None:
        if self._refresh_coalescing_depth:
            self._refresh_pending = True
            return
        if self._has_prerequisites():
            self._refresh_points_layer()
        else:
            self._remove_points_layer()
        self._refresh_status()

    def set_selection_click_handler(
        self, handler: Callable[[object, int, int], None] | None
    ) -> None:
        self._selection_click_handler = handler

    def enable(self) -> None:
        self._on_place_clicked()

    def disable(self) -> None:
        self._disable_internal()

    def exit_place_mode(self, *, reason: str) -> None:
        self._disable_internal(reason=reason)
        self._refresh_status()

    def clear_history(self) -> None:
        self._history.clear()

    def clear_history_for_layer(self, layer: object) -> None:
        self._history.clear_for_layer(layer)

    def latest_workspace_token(self) -> int | None:
        return self._history.latest_token()

    def undo(self, token: object | None = None) -> bool:
        if not self._history.undo(self.state, token=token):
            self._refresh_status()
            return False
        self._refresh_points_layer()
        self._refresh_status()
        self.annotation_changed.emit()
        return True

    def can_undo(self, token: object | None = None) -> bool:
        return self._history.can_undo(self.state, token=token)

    # Click / marker handlers (testable) ------------------------------

    def handle_click(self, row: float, col: float) -> None:
        """Place or move a point for the currently selected cilium."""
        if not self._enabled or not self._has_prerequisites():
            return
        self._handle_placement_click(row=row, col=col)

    def _handle_placement_click(self, *, row: float, col: float) -> None:
        cilium_id = self._selected_cilium_id()
        if cilium_id is None:
            self._show_result("Select a cilium first.")
            return
        if self.placement_controller.current_mode is not BasalPlacementMode.PLACING:
            return
        armed_cilium_id = self.placement_controller.armed_cilium_id
        if armed_cilium_id != cilium_id:
            self._disable_internal(reason="selection_changed")
            return
        mask_layer = self.state.layers.mask_layer
        if mask_layer is None:
            return
        mask = np.asarray(mask_layer.data)
        click_row = int(round(row))
        click_col = int(round(col))
        click_is_valid = (
            0 <= click_row < mask.shape[0]
            and 0 <= click_col < mask.shape[1]
            and is_click_on_or_near_cilium(
                mask,
                row=click_row,
                col=click_col,
                cilium_id=cilium_id,
                radius=BASAL_PLACEMENT_VALIDATION_RADIUS_PX,
            )
        )
        if not click_is_valid:
            self._show_result(f"Click on or near cilium {cilium_id} to place the basal body.")
            return
        annotator_error = self._annotator_error_message()
        if annotator_error is not None:
            self._show_result(annotator_error)
            self._refresh_controls()
            return
        self._commit_placement(cilium_id=cilium_id, row=row, col=col)

    def _commit_placement(self, *, cilium_id: int, row: float, col: float) -> None:
        # The point on the canvas is the result; an earlier refusal is stale.
        self._result_text = ""
        self._decision_controller.commit_placement(
            cilium_id=cilium_id, row=row, col=col
        )

    def mark_not_visible(self) -> None:
        """Record a not-visible basal-body status for the selected cilium."""
        self._decision_controller.mark_not_visible()

    def _unassigned_cilium_ids(self) -> tuple[int, ...]:
        return self._decision_controller.unassigned_cilium_ids()

    def mark_all_unassigned_not_visible(self) -> None:
        """Record not-visible for every cilium with no basal-body record."""
        self._decision_controller.mark_all_unassigned_not_visible()

    def clear_selected(self) -> None:
        """Remove any record for the currently selected cilium."""
        self._decision_controller.clear_selected()

    def discard_suggestions(self) -> None:
        """Remove suggested basal-body points, keeping human decisions."""
        self._decision_controller.discard_suggestions()

    def _mark_basal_suggestion_pass_complete(self) -> None:
        """Record that a basal suggestion pass has run for this sample.

        Unlocks the bulk "Mark remaining not visible" action: the
        predictor has now had its chance, so sweeping the remaining
        undecided cilia to not-visible is a safe finishing step. The
        caller refreshes controls after this flips the flag.
        """
        self._basal_suggestion_pass_ran = True

    def suggest_basal_bodies(self) -> None:
        """Dispatch the centrosome-channel suggestion off the GUI thread.

        Returns immediately. The worker copies layer arrays, computes
        the input hash, and enumerates cilia on its own thread before
        per-cilium results stream back via
        ``BasalBodyWorker.cilium_completed``. Those results mutate
        ``state.basal_body`` on the GUI thread; the layer refresh,
        final status text, and ``annotation_changed`` signal all fire
        from the suggestion-run controller's ``on_finished`` once the
        worker is exhausted (success, cancel, or failure).
        """
        self._suggestion_run_controller.suggest_basal_bodies()

    def cancel_basal_body_run(self, *, discard_results: bool = False) -> None:
        """Request cooperative cancellation of an active suggest run.

        Safe to call from the GUI thread when no run is active: a no-op
        in that case. The widget's close handler calls this alongside
        ``RunSection.cancel_all_runs()`` so every off-thread inference
        worker is signalled before the wait.
        """
        self._suggestion_run_controller.cancel_run(discard_results=discard_results)

    def is_basal_body_running(self) -> bool:
        return self._suggestion_run_controller.is_running()

    def active_basal_body_thread(self) -> QThread | None:
        """Return the live worker thread or ``None`` when idle.

        Used by the dock's close handler to fold the basal-body worker
        into the same wait-and-orphan grace as nucleus and cilium runs.
        """
        return self._suggestion_run_controller.active_thread()

    def accept_selected_suggestion(self) -> None:
        """Convert the selected prediction into a human record."""
        self._decision_controller.accept_selected_suggestion()

    def accept_remaining_suggestions(self) -> None:
        """Convert all valid predicted basal-body points to annotated."""
        self._decision_controller.accept_remaining_suggestions()

    # Internal helpers -------------------------------------------------

    def _record_snapshot(self, snapshot: _BasalBodySnapshot) -> None:
        if self._history.record_snapshot(snapshot, self.state):
            self.edit_recorded.emit()

    def _record_run_annotation_change(
        self,
        cilium_id: int,
        before: BasalBodyAnnotation | None,
    ) -> None:
        if self._history.record_run_annotation_change(
            self.state,
            cilium_id=cilium_id,
            before=before,
        ):
            self.edit_recorded.emit()

    def _on_place_clicked(self) -> None:
        if not self._has_prerequisites():
            self._enabled = False
            self._refresh_status()
            return
        if self._placement_layer() is None:
            self._enabled = False
            self._show_result(CENTROSOME_CHANNEL_NOT_OPEN)
            self._refresh_controls()
            return
        annotator_error = self._annotator_error_message()
        if annotator_error is not None:
            self._enabled = False
            self._show_result(annotator_error)
            self._refresh_controls()
            return
        cilium_id = self._selected_cilium_id()
        if cilium_id is None:
            self._enabled = False
            self._show_result("Select a cilium first.")
            self._refresh_controls()
            return
        self._enter_place_mode(cilium_id)
        self._refresh_status()

    def _enter_place_mode(self, cilium_id: int) -> None:
        self._result_text = ""
        self._enabled = True
        self.placement_controller.enter_placing(cilium_id=cilium_id)
        self._bind_click_callback()

    def _disable_internal(self, *, reason: str = "done") -> None:
        self._enabled = False
        self._unbind_click_callback()
        if self.placement_controller.current_mode is not BasalPlacementMode.OFF:
            self.placement_controller.exit_to_off(reason=reason)

    def _on_placement_mode_changed(
        self,
        _old: BasalPlacementMode,
        new: BasalPlacementMode,
        _reason: str,
    ) -> None:
        if hasattr(self, "enable_button"):
            self.enable_button.setText(
                "Place point" if new is not BasalPlacementMode.PLACING else "Click the base…"
            )
            self.enable_button.setEnabled(new is not BasalPlacementMode.PLACING)

    def _on_selected_ids_changed(self, selected_ids: tuple[int, ...]) -> None:
        if self.placement_controller.current_mode is not BasalPlacementMode.PLACING:
            return
        armed_cilium_id = self.placement_controller.armed_cilium_id
        if selected_ids == (armed_cilium_id,):
            return
        self._disable_internal(reason="selection_changed")
        self._refresh_status()

    def _clear_all_annotations(self) -> None:
        self._decision_controller.clear_all_annotations()

    def _has_centrosome_channel(self) -> bool:
        """Whether review is open and the image has a centrosome stain to place points on."""

        return self._basal_review_open() and self._resolved_basal_body_marker_id() is not None

    def _note_model_points(self) -> bool:
        """Whether a cilium model's base points are on this image."""

        return any(
            is_model_predicted_record(record)
            for record in self.state.basal_body.annotations.values()
        )

    def _basal_review_open(self) -> bool:
        """Whether review is open: on every image with bound channels, unless turned off.

        A channel-role conflict on the Load images tab also closes it, since which
        channel is which is undecided until the conflict is resolved.
        """

        if self._has_role_conflict():
            return False
        return self.state.basal_body.review_applies_to_current_sample(
            self.state.channels,
            spec_overrides=self._current_spec_overrides(),
        )

    def _model_points_note(self) -> str:
        """The sentence naming the models that placed the points, or empty."""

        sources = predicted_point_sources(self.state.basal_body.annotations)
        return model_points_sentence(
            [
                (None if profile_id is None else placing_model_name(profile_id), count)
                for profile_id, count in sources.model_points
            ],
            stain_suggestions=sources.stain_suggestions,
        )

    def _resolved_basal_body_marker_id(self) -> str | None:
        """Return the marker_id of the centrosome channel, or ``None``.

        The basal-body overlay layer renders against this channel's
        contrast, whichever centrosome marker it carries.
        """

        channels = self.state.channels
        if channels is None:
            return None
        assignment = basal_body_image_channel(channels, self.state.marker_library())
        return None if assignment is None else assignment.marker_id

    def _basal_body_recipe(self) -> BasalBodyRecipe | None:
        """The suggestion recipe registered for the centrosome channel's marker, if any."""

        marker_id = self._resolved_basal_body_marker_id()
        return None if marker_id is None else BASAL_BODY_RECIPES.get(marker_id)

    def _no_recipe_text(self) -> str | None:
        """Why Suggest points cannot run on this image, or ``None`` when it can.

        The suggestion reads a stain whose recipe is registered (pericentrin).
        On any other image, one with another centrosome stain or with none,
        every point is placed by hand.
        """

        marker_id = self._resolved_basal_body_marker_id()
        if marker_id is not None and marker_id in BASAL_BODY_RECIPES:
            return None
        library = self.state.marker_library()

        def display(mid: str) -> str:
            # A marker's name mid-sentence: "Pericentrin" reads as
            # "pericentrin", while names whose capitals carry meaning
            # (ARL13B) are kept as written.
            entry = library.get(mid)
            name = entry.display_name if entry is not None else mid
            return name[:1].lower() + name[1:] if name[1:].islower() else name

        recipe_markers = " or ".join(display(mid) for mid in BASAL_BODY_RECIPES)
        this_image = (
            f"This image's centrosome channel is {display(marker_id)}"
            if marker_id is not None
            else f"This image has no {recipe_markers} channel"
        )
        how_to_place = (
            "place each basal body on that image by hand"
            if marker_id is not None
            else "place each basal body by hand by clicking the cilium's base end"
        )
        return (
            f"Points are suggested only on {recipe_markers} images, the stain "
            f"the suggestion's focus bounds were set for. {this_image}: "
            f"{how_to_place}, or mark it not visible."
        )

    def _current_spec_overrides(self) -> SpecOverrides | None:
        """Return the active per-sample spec overrides, or ``None``.

        The Load-tab SpecOverrides editor writes to
        ``state.spec_overrides``; the basal-body section reads the
        value here so the section's visibility tracks the per-sample
        disable toggle in real time.
        """

        return getattr(self.state, "spec_overrides", None)

    def _has_role_conflict(self) -> bool:
        if self._sample_loader_section is None:
            return False
        return bool(self._sample_loader_section.has_role_conflict())

    def _missing_channel_reason(self) -> str:
        """Why basal-body review is closed on this image.

        Four states close it: no sample loaded, a same-channel conflict on
        Load, an image with no channel markers named, and the image's
        per-image setting turning basal bodies off. Each message names the action the
        annotator can take.
        """

        if self.state.identity.sample_id is None:
            return _NO_SAMPLE_TOOLTIP
        if self._has_role_conflict():
            return _ROLE_CONFLICT_TOOLTIP
        if self.state.channels is None or len(self.state.channels) == 0:
            return _NO_CHANNELS_TOOLTIP
        return _BASAL_BODIES_TURNED_OFF_TOOLTIP

    def _has_cilium_schema(self) -> bool:
        return (
            self.state.schema is not None
            and self.state.schema.schema_id == CILIUM_INSTANCE.schema_id
        )

    def _primary_schema_id(self) -> str | None:
        return self.state.schema.schema_id if self.state.schema is not None else None

    def _has_prerequisites(self) -> bool:
        return (
            self._basal_review_open()
            and self._has_cilium_schema()
            and self._viewer_has_layer(self.state.layers.mask_layer)
        )

    def _selected_cilium_id(self) -> int | None:
        selected_ids = tuple(self.state.selected_ids)
        if len(selected_ids) != 1:
            return None
        try:
            cilium_id = int(selected_ids[0])
        except (TypeError, ValueError):
            return None
        if cilium_id < 1:
            return None
        active_target = getattr(self.state, "active_annotate_target", None)
        if active_target == "nucleus":
            return None
        seeds = self.state.selected_instance_seeds_yx
        if (
            active_target is None
            and ("nucleus", cilium_id) in seeds
            and ("cilium", cilium_id) not in seeds
        ):
            return None
        if self._seed_for_cilium(cilium_id) is None:
            return None
        self._sync_selected_cilium_state(cilium_id)
        return cilium_id

    def _sync_selected_cilium_state(self, cilium_id: int) -> None:
        seed_yx = self._seed_for_cilium(cilium_id)
        if seed_yx is None:
            return
        changed = False
        if self.state.selection.seed_for("cilium", cilium_id) != seed_yx:
            self.state.selection.record_seed("cilium", cilium_id, *seed_yx)
            changed = True
        mask_layer = self.state.layers.mask_layer
        if mask_layer is not None:
            if int(getattr(mask_layer, "selected_label", 0)) != int(cilium_id):
                set_selected_label(mask_layer, int(cilium_id))
        self.state.selection.set_active_nucleus_object(None)
        if changed:
            self.selection_changed.emit()

    def _seed_for_cilium(self, cilium_id: int) -> tuple[int, int] | None:
        mask_layer = self.state.layers.mask_layer
        if mask_layer is None:
            return None
        object_mask = self.state.cilium_object_masks.get(int(cilium_id))
        return representative_object_pixel(
            np.asarray(mask_layer.data),
            int(cilium_id),
            preferred_seed=self.state.selected_instance_seeds_yx.get(
                ("cilium", int(cilium_id))
            ),
            fallback_object_mask=object_mask,
        )

    def _refresh_selected_cilium_status_row(
        self,
        *,
        cilium_id: int | None,
        current_record: BasalBodyAnnotation | None,
        has_prerequisites: bool,
        placing: bool,
    ) -> None:
        """Populate the structured selected-cilium status row.

        Each label carries one piece of state so the annotator can read
        id, current basal state, point coordinates (when present), and
        the recommended next action without parsing a long sentence.
        """

        status_line = _basal_status_line_for(
            cilium_id=cilium_id,
            record=current_record,
            has_prerequisites=has_prerequisites,
        )
        self._review_actions_group.populate_selected_status_labels(status_line)

    def current_basal_status_line(self) -> BasalStatusLine:
        has_prerequisites = (
            self._basal_review_open()
            and self._has_cilium_schema()
            and self._viewer_has_layer(self.state.layers.mask_layer)
        )
        cilium_id = self._selected_cilium_id() if has_prerequisites else None
        current_record = (
            self.state.basal_body.annotation_for(cilium_id) if cilium_id is not None else None
        )
        return _basal_status_line_for(
            cilium_id=cilium_id,
            record=current_record,
            has_prerequisites=has_prerequisites,
        )

    def _refresh_status(self) -> None:
        self._refresh_controls()
        if self._suggestion_run_controller.is_running():
            self.status_label.setVisible(True)
            if self._suggestion_run_controller.abandon_results:
                self.status_label.setText(
                    "Finishing cancelled basal-body suggestion before continuing."
                )
            return
        if not self._basal_review_open():
            self._result_text = ""
            self.status_label.setVisible(True)
            self.status_label.setText(self._missing_channel_reason())
            return
        if self.state.layers.mask_layer is None:
            self._result_text = ""
            self.status_label.setVisible(True)
            self.status_label.setText(_MISSING_CILIUM_MASK_TEXT)
            return
        if not self._has_cilium_schema():
            self._result_text = ""
            self.status_label.setVisible(True)
            self.status_label.setText(missing_cilium_schema_text(self._primary_schema_id()))
            return
        # With review open, the counts, the queue and the selected-cilium
        # line say where review stands; the status line carries only the
        # last action's result, when there is one.
        if self._result_text and dict(self.state.basal_body.annotations) != self._result_records:
            self._result_text = ""
        self.status_label.setText(self._result_text)
        self.status_label.setVisible(bool(self._result_text))

    def _show_result(self, text: str) -> None:
        """Put an action's result or refusal on the status line and keep it there."""

        self._result_text = text
        self._result_records = dict(self.state.basal_body.annotations)
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def _refresh_controls(self) -> None:
        has_roles = self._basal_review_open()
        has_centrosome_channel = self._has_centrosome_channel()
        no_recipe_text = self._no_recipe_text() if has_roles else None
        has_mask = self._viewer_has_layer(self.state.layers.mask_layer)
        has_cilium_schema = self._has_cilium_schema()
        has_prerequisites = has_roles and has_cilium_schema and has_mask
        cilium_id = self._selected_cilium_id() if has_prerequisites else None
        current_record = (
            self.state.basal_body.annotation_for(cilium_id) if cilium_id is not None else None
        )
        placing = self.placement_controller.current_mode is BasalPlacementMode.PLACING
        placement_layer = self._placement_layer()
        annotator = self._annotator_text()
        annotator_present = bool(annotator)
        annotator_valid = (
            annotator_present and not is_unacceptable_annotator_identity(annotator)
        )
        selected_has_acceptable_prediction = (
            cilium_id is not None
            and annotator_valid
            and current_record is not None
            and current_record.status == "predicted"
            and current_record.row_px is not None
            and current_record.col_px is not None
        )
        has_acceptable_predictions = any(
            record.status == "predicted"
            and record.row_px is not None
            and record.col_px is not None
            for record in self.state.basal_body.annotations.values()
        )
        # Discard removes the whole machine suggestion tier, so it enables
        # whenever any predicted record exists, even a degenerate one that
        # accept would skip.
        has_suggestions = any(
            record.status == "predicted"
            for record in self.state.basal_body.annotations.values()
        )
        suggestion_blocker = self._suggestion_blocker()
        have_records = bool(self.state.basal_body.annotations)
        unassigned_ids = self._unassigned_cilium_ids()
        needs_review_ids = self._needs_basal_review_cilium_ids()
        selected_has_record = (
            cilium_id is not None and cilium_id in self.state.basal_body.annotations
        )
        controls = basal_control_presentation_for(
            BasalControlInputs(
                has_roles=has_roles,
                has_mask=has_mask,
                has_cilium_schema=has_cilium_schema,
                primary_schema_id=self._primary_schema_id(),
                has_records=have_records,
                run_active=self._suggestion_run_controller.is_running(),
                run_abandon_results=self._suggestion_run_controller.abandon_results,
                suggestion_blocker=suggestion_blocker,
                selected_cilium_id=cilium_id,
                placing=placing,
                annotator_present=annotator_present,
                annotator_valid=annotator_valid,
                placement_layer_available=placement_layer is not None,
                missing_channel_reason=self._missing_channel_reason(),
                selected_has_acceptable_prediction=selected_has_acceptable_prediction,
                has_acceptable_predictions=has_acceptable_predictions,
                has_suggestions=has_suggestions,
                # With no recipe for the centrosome marker there is no
                # suggestion to wait for, so the bulk not-visible sweep is
                # open from the start.
                suggestion_pass_ran=(
                    self._basal_suggestion_pass_ran or no_recipe_text is not None
                ),
                selected_has_record=selected_has_record,
                unassigned_count=len(unassigned_ids),
                needs_review_present=bool(needs_review_ids),
                has_centrosome_channel=has_centrosome_channel,
            )
        )
        model_count = sum(
            1
            for record in self.state.basal_body.annotations.values()
            if is_model_predicted_record(record)
        )
        stain_count = (
            sum(
                1
                for record in self.state.basal_body.annotations.values()
                if record.status == "predicted"
            )
            - model_count
        )
        # With no predicted record yet, the buttons name the kind this image
        # produces: model points only where a cilium model has placed some on
        # an image without a centrosome channel, suggestions otherwise.
        wording = predicted_point_wording(
            stain_count=stain_count,
            model_count=model_count,
            has_centrosome_channel=no_recipe_text is None or model_count == 0,
        )
        predicted_filter = self.review_filter_buttons.get("predicted")
        self.accept_remaining_button.setText(wording.accept_label)
        self.discard_suggestions_button.setText(wording.discard_label)
        if predicted_filter is not None:
            predicted_filter.setText(wording.filter_label)
            # Which model placed the points is said where they are filtered.
            model_points_note = self._model_points_note() if has_prerequisites else ""
            predicted_filter.setToolTip(
                " ".join(
                    part for part in (wording.filter_tooltip, model_points_note) if part
                )
            )
        # The Suggest button reads a stain a recipe is registered for. On any
        # other image it stays, disabled, with the reason in its tooltip, and
        # the recipe's parameters, which mean nothing there, are hidden.
        has_recipe = has_roles and no_recipe_text is None
        self.recipe_options_group.setVisible(has_recipe)
        self.suggest_basal_body_button.setVisible(has_roles)
        self._refresh_empty_state_visibility(has_prerequisites=has_prerequisites)
        if hasattr(self, "_review_status_group"):
            self._review_status_group.set_review_summary(
                self._short_coverage_summary(),
                visible=has_prerequisites,
                label=self.review_summary_label,
            )
        if hasattr(self, "_review_queue_group"):
            self._review_queue_group.set_open_queue_summary(
                self._open_queue_summary(),
                visible=has_prerequisites,
                label=self.review_queue_summary_label,
            )
        self.review_title_note_changed.emit(
            self.review_title_note() if has_prerequisites else ""
        )

        _apply_control_state(self._group, controls.group)
        if not has_roles:
            if self._enabled:
                self._disable_internal()
        elif not has_cilium_schema:
            if self._enabled:
                self._disable_internal()
        else:
            if not has_mask:
                self._unbind_click_callback()
            elif self._click_callback_needs_rebind():
                self._bind_click_callback()

        _apply_control_state(self.suggest_basal_body_button, controls.suggest_button)
        _apply_control_state(
            self.discard_suggestions_button, controls.discard_suggestions_button
        )
        _apply_control_state(self.enable_button, controls.place_button)
        _apply_control_state(self.clear_all_button, controls.clear_all_button)

        # Review decisions are not point-placement mode. Only image-click
        # placement is gated by ``self._enabled``; accepting, marking, or
        # clearing a selected cilium must stay available during review.
        if (
            self.placement_controller.current_mode is BasalPlacementMode.PLACING
            and cilium_id != self.placement_controller.armed_cilium_id
        ):
            self._disable_internal(reason="selection_changed")
        _apply_control_state(self.not_visible_button, controls.mark_absent_button)
        self.selected_cilium_label.setText(
            _selected_cilium_text(
                cilium_id=cilium_id,
                record=current_record,
                has_prerequisites=has_prerequisites,
            )
        )
        self._refresh_selected_cilium_status_row(
            cilium_id=cilium_id,
            current_record=current_record,
            has_prerequisites=has_prerequisites,
            placing=placing,
        )
        base_tip_preview_text = self._base_tip_preview_text(
            cilium_id=cilium_id,
            has_prerequisites=has_prerequisites,
        )
        self.base_tip_preview_label.setText(base_tip_preview_text)
        self.base_tip_preview_label.setVisible(
            base_tip_preview_text.startswith("Base/tip: base ")
        )
        _apply_control_state(
            self.accept_suggestion_button, controls.accept_suggestion_button
        )
        _apply_control_state(self.accept_remaining_button, controls.accept_remaining_button)
        # The bulk-absent button stays visible even when disabled, so its
        # tooltip always names the binding cause (no unassigned cilia, no
        # annotator identity, or a missing prerequisite).
        _apply_control_state(
            self.mark_all_unassigned_button, controls.mark_all_unassigned_button
        )
        _apply_control_state(
            self.show_next_unreviewed_button, controls.show_next_unreviewed_button
        )
        self.action_bar_widget.setVisible(cilium_id is not None)
        # Clear-annotation does not need annotator identity: removing
        # a record is not an annotation event, but it still requires a
        # cilium selected with a record to clear.
        _apply_control_state(self.clear_selected_button, controls.clear_selected_button)

        self._refresh_review_halos()
        self._refresh_id_overlay()
        self._refresh_review_table()

    def _refresh_empty_state_visibility(self, *, has_prerequisites: bool) -> None:
        self.empty_state_banner.setVisible(not has_prerequisites)
        self._group.setVisible(has_prerequisites)

    def _short_coverage_summary(self) -> str:
        return present_basal_short_coverage_summary(self._coverage_counts())

    def _open_queue_summary(self) -> str:
        return present_basal_open_queue_summary(self._coverage_counts())

    def review_title_note(self) -> str:
        """The review counts as the folded Basal bodies title shows them."""

        return basal_review_title_note(self._coverage_counts())

    def _coverage_counts(self) -> basal_body_state.BasalCoverageSummary:
        mask_layer = self.state.layers.mask_layer
        return basal_coverage_summary_for(
            basal_body_annotations=self.state.basal_body.annotations,
            cilium_ids=cilium_ids_for_state(self.state),
            has_cilium_mask=mask_layer is not None,
        )

    # Review queue ----------------------------------------------------

    def _on_review_filter_clicked(self, button: QPushButton) -> None:
        self._review_queue_controller.on_review_filter_clicked(
            button,
            valid_filters=_BASAL_REVIEW_FILTERS,
        )

    def _on_review_sort_changed(self, _index: int) -> None:
        self._review_queue_controller.on_review_sort_changed(_index)

    def _refresh_review_table(self) -> None:
        self._review_queue_controller.refresh_review_table()

    def _review_row_provider(self) -> basal_body_state.BasalReviewRowProvider:
        return self._review_queue_controller.review_row_provider()

    def _basal_review_state(self, cilium_id: int) -> str:
        return self._review_queue_controller.basal_review_state(cilium_id)

    def _on_review_table_cell_clicked(self, row: int, _column: int) -> None:
        self._review_queue_controller.on_review_table_cell_clicked(row, _column)

    def next_unreviewed(self) -> None:
        self._review_queue_controller.next_unreviewed()

    def _needs_basal_review_cilium_ids(self) -> list[int]:
        return self._review_queue_controller.needs_basal_review_cilium_ids()

    def _center_and_select_cilium(self, cilium_id: int) -> None:
        if self.state.layers.mask_layer is None:
            return
        anchor = cilium_anchor_for_state(self.state, int(cilium_id))
        if anchor is None:
            return
        centroid, seed_yx = anchor
        self.viewer.camera.center = centroid
        self.state.selection.select_cilium_for_review(int(cilium_id), seed_yx=seed_yx)
        set_selected_label(
            self.state.layers.mask_layer,
            int(cilium_id),
        )
        self.selection_changed.emit()
        self._refresh_status()

    def _suggestion_blocker(self) -> str | None:
        if self.state.image_layer is None and not self.state.image_layers:
            return "Open an image first."
        if not self._basal_review_open():
            return self._missing_channel_reason()
        no_recipe = self._no_recipe_text()
        if no_recipe is not None:
            return no_recipe
        if self._basal_body_image_layer() is None:
            return CENTROSOME_CHANNEL_NOT_OPEN
        if self.state.layers.mask_layer is None:
            return _MISSING_CILIUM_MASK_TEXT
        if not self._has_cilium_schema():
            return missing_cilium_schema_text(self._primary_schema_id())
        if not module_available("skimage"):
            return (
                "scikit-image is not installed; install the inference dependencies "
                "before suggesting basal bodies."
            )
        if not _valid_pixel_size_um(self.state.pixel_size.value):
            return (
                f"{pixel_size_requirement()} "
                "on the Load images tab before suggesting basal bodies."
            )
        return self._unset_recipe_parameter_text()

    def _unset_recipe_parameter_text(self) -> str | None:
        """Name the suggestion parameters still at zero, or ``None`` when both are set.

        The pericentrin recipe is uncalibrated, so neither spin box carries a
        default: both start at zero and a run is refused until the annotator
        enters positive values.
        """
        unset = []
        if self.max_distance_um_spin.value() <= 0.0:
            unset.append("pericentrin search distance")
        if self.dilation_radius_px_spin.value() <= 0:
            unset.append("search widening")
        if not unset:
            return None
        return f"Enter the {' and the '.join(unset)} above zero."

    def _set_reviewed_parent_link_base(
        self,
        cilium_id: int,
        *,
        row: float,
        col: float,
    ) -> None:
        link = self.state.link.links.get(int(cilium_id))
        if link is None:
            return
        self.state.link.set_link(
            int(cilium_id),
            reviewed_parent_link_with_base(
                link,
                row=float(row),
                col=float(col),
            ),
        )

    def _clear_parent_link_base(self, cilium_id: int) -> None:
        link = self.state.link.links.get(int(cilium_id))
        if link is None:
            return
        if link.base_row_px is None and link.base_col_px is None:
            return
        self.state.link.set_link(
            int(cilium_id),
            replace(
                link,
                base_row_px=None,
                base_col_px=None,
                base_inference_hash=None,
            ),
        )

    def _base_tip_preview_text(
        self,
        *,
        cilium_id: int | None,
        has_prerequisites: bool,
    ) -> str:
        if not has_prerequisites:
            return "Base/tip: unavailable"
        if cilium_id is None:
            return "Base/tip: select cilium"
        base = self._reviewed_parent_link_base(cilium_id)
        if base is None:
            return "Base/tip: no reviewed base"
        tip = self._preview_tip_from_mask(cilium_id, base=base)
        if tip is None:
            return "Base/tip: no mask pixels"
        orientation = self._preview_orientation_deg(base=base, tip=tip)
        if orientation is None:
            orientation_text = "orientation unavailable"
        else:
            orientation_text = f"orientation {orientation:.1f} deg"
        return (
            "Base/tip: "
            f"base ({base[0]:.1f}, {base[1]:.1f}), "
            f"tip ({tip[0]:.1f}, {tip[1]:.1f}), "
            f"{orientation_text}"
        )

    def _reviewed_parent_link_base(self, cilium_id: int) -> np.ndarray | None:
        link = self.state.link.links.get(int(cilium_id))
        if link is None:
            return None
        if link.assignment_source not in REVIEWED_ASSIGNMENT_SOURCES:
            return None
        if link.base_row_px is None or link.base_col_px is None:
            return None
        return np.asarray(
            [float(link.base_row_px), float(link.base_col_px)],
            dtype=np.float64,
        )

    def _preview_tip_from_mask(
        self,
        cilium_id: int,
        *,
        base: np.ndarray,
    ) -> np.ndarray | None:
        if self.state.layers.mask_layer is None:
            return None
        mask = np.asarray(self.state.layers.mask_layer.data)
        return farthest_label_pixel_to_point(
            mask,
            label_id=int(cilium_id),
            target_point=base,
        )

    def _preview_orientation_deg(
        self,
        *,
        base: np.ndarray,
        tip: np.ndarray,
    ) -> float | None:
        from ciliascope.numerics.centerline.orientation import orientation_deg

        value = orientation_deg(base, tip)
        return None if value is None else float(value)

    def _basal_body_image_layer(self):
        """Return the image layer of the centrosome channel.

        Basal bodies are placed on this image and the suggestion reads it.
        Returns ``None`` when no channel carries a centrosome marker.
        """

        channels = self.state.channels
        if channels is None:
            return None
        assignment = basal_body_image_channel(channels, self.state.marker_library())
        if assignment is None:
            return None
        layers = tuple(self.state.image_layers or ())
        if 0 <= assignment.index < len(layers):
            return layers[assignment.index]
        return None

    # Review halos and IDs --------------------------------------------

    def _refresh_review_halos(self) -> None:
        self._review_halo_overlay_controller.refresh_review_halos(
            review_halo_signature=self._review_halo_signature,
            append_review_halo_for_label=self._append_review_halo_for_label,
            remove_review_halo_layer=self._remove_review_halo_layer,
        )

    def _review_halo_signature(self) -> tuple[object, ...]:
        return self._review_halo_overlay_controller.review_halo_signature()

    def _append_review_halo_for_label(
        self,
        *,
        paths: list[np.ndarray],
        edge_colors: list[tokens.CanvasColor],
        edge_widths: list[float],
        label_id: int,
        state: str,
    ) -> None:
        self._review_halo_overlay_controller.append_review_halo_for_label(
            paths=paths,
            edge_colors=edge_colors,
            edge_widths=edge_widths,
            label_id=label_id,
            state=state,
            label_contours=self._label_contours,
            halo_color_for_state=self._halo_color_for_state,
        )

    def _label_contours(self, *, label_id: int) -> tuple[np.ndarray, ...]:
        return self._review_halo_overlay_controller.label_contours(
            label_id=label_id,
            cached_cilium_label_seeds=self._cached_cilium_label_seeds,
        )

    def _cached_cilium_label_seeds(self) -> dict[int, tuple[int, int]]:
        return self._review_halo_overlay_controller.cached_cilium_label_seeds()

    def _halo_color_for_state(self, state: str) -> tokens.CanvasColor:
        return self._review_halo_overlay_controller.halo_color_for_state(state)

    def _remove_review_halo_layer(self) -> None:
        self._review_halo_overlay_controller.remove_review_halo_layer()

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

    def _refresh_id_overlay(self) -> None:
        self._review_id_overlay_controller.refresh_id_overlay(
            id_overlay_signature=self._id_overlay_signature,
            id_overlay_points_labels_states=self._id_overlay_points_labels_states,
            refresh_id_text_outline_layer=self._refresh_id_text_outline_layer,
            refresh_id_light_text_layer=self._refresh_id_light_text_layer,
            remove_id_overlay_layer=self._remove_id_overlay_layer,
            remove_id_hatch_layer=self._remove_id_hatch_layer,
        )

    def _id_overlay_signature(self) -> tuple[object, ...]:
        return self._review_id_overlay_controller.id_overlay_signature()

    def _review_id_overlay_provider(
        self,
        *,
        cilium_centroids: dict[int, np.ndarray] | None = None,
    ) -> BasalReviewIdOverlayProvider:
        return self._review_id_overlay_controller.review_id_overlay_provider(
            cilium_centroids=cilium_centroids,
        )

    def _overlay_contrast_for_marker(self, marker_id: str) -> tuple[float, float, float, float]:
        """Return the OKLab-derived contrast colour for the named marker.

        Wraps `overlay_contrast.contrast_color_for_marker` against the
        annotator's currently-saved channel-colour preferences. The
        helper is read on every refresh so a swatch change picks up
        without a tab toggle.
        """

        library = self.state.marker_library()
        marker_colors = self._load_preferences().resolved_channel_marker_colors(
            (marker_id,), library=library
        )
        return overlay_contrast.contrast_color_for_marker(
            marker_id, marker_colors=marker_colors, library=library
        )

    def _refresh_id_light_text_layer(
        self,
        data: np.ndarray,
        labels: list[str],
        states: list[str],
    ) -> None:
        self._review_id_overlay_controller.refresh_id_light_text_layer(
            data=data,
            labels=labels,
            states=states,
        )

    def _refresh_id_text_outline_layer(
        self,
        data: np.ndarray,
        labels: list[str],
    ) -> None:
        self._review_id_overlay_controller.refresh_id_text_outline_layer(
            data=data,
            labels=labels,
        )

    def _id_overlay_points_labels_states(
        self,
    ) -> tuple[list[np.ndarray], list[str], list[str], list[str]]:
        return self._review_id_overlay_controller.id_overlay_points_labels_states()

    def _cached_cilium_centroids(self) -> dict[int, np.ndarray]:
        return self._review_id_overlay_controller.cached_cilium_centroids()

    def _remove_id_overlay_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_overlay_layer()

    def _remove_id_text_outline_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_text_outline_layer()

    def _remove_id_light_text_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_light_text_layer()

    def _remove_id_hatch_layer(self) -> None:
        self._review_id_overlay_controller.remove_id_hatch_layer()

    # Points layer -----------------------------------------------------

    def _refresh_points_layer(self) -> None:
        self._points_layer_controller.refresh_points_layer(self._sync_points_layer)

    def _sync_points_layer(
        self,
        attr: str,
        triples: list[tuple[int, float, float]],
        *,
        name: str,
        face_color: tokens.CanvasColor,
        edge_color: tokens.CanvasColor,
    ) -> None:
        self._points_layer_controller.sync_points_layer(
            attr,
            triples,
            name=name,
            face_color=face_color,
            edge_color=edge_color,
        )

    def _remove_points_layer(self) -> None:
        self._points_layer_controller.remove_points_layer()

    # napari click wiring ---------------------------------------------

    def _connect_layer_events(self) -> None:
        connect_viewer_layer_removed(self.viewer, self._on_layer_removed)

    def _on_layer_removed(self, event) -> None:
        removed_layer = getattr(event, "value", None)
        if removed_layer is None:
            return
        if layer_removal_cancelled_by_widget(self.viewer, removed_layer):
            return
        handled = False
        removed_mask_layer = (
            same_layer(removed_layer, self.state.layers.mask_layer)
            or same_layer(removed_layer, self._suggestion_run_controller.mask_layer)
            or (self.state.layers.mask_layer is None and is_labels_layer(removed_layer))
        )
        if removed_mask_layer:
            self.clear_history_for_layer(removed_layer)
            self.cancel_basal_body_run(discard_results=True)
            self.state.layers.forget_if_matches(
                removed_layer,
                equality_fn=same_layer,
            )
            self.state.basal_body.clear()
            self._remove_review_halo_layer()
            self._remove_id_overlay_layer()
            handled = True
        if self._click_callback_targets_layer(removed_layer):
            if self.placement_controller.current_mode is BasalPlacementMode.PLACING:
                self._disable_internal(reason="mask_replaced")
            self._unbind_click_callback()
            handled = True
        if same_layer(removed_layer, self.points_layer):
            self.points_layer = None
            handled = True
        if same_layer(removed_layer, self.suggested_points_layer):
            self.suggested_points_layer = None
            handled = True
        if same_layer(removed_layer, self.review_halo_layer):
            self.review_halo_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_overlay_layer):
            self.id_overlay_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_overlay_text_outline_layer):
            self.id_overlay_text_outline_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_overlay_light_text_layer):
            self.id_overlay_light_text_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if same_layer(removed_layer, self.id_hatch_layer):
            self.id_hatch_layer = None
            self.invalidate_overlay_cache()
            handled = True
        if not handled:
            return
        self.refresh_controls()
        # A person deleting the cilium mask layer voids the basal-body
        # records, which is a change to report. This section taking down its
        # own overlay layers changes no record, and the loader retiring the
        # layers of the image being replaced is not an edit of either image.
        if removed_mask_layer and not sample_layer_retirement_active_for_viewer(
            self.viewer
        ):
            self.annotation_changed.emit()

    def _bind_click_callback(self) -> None:
        from ciliascope_napari.shared.interaction.mouse_callback_guards import left_click_only

        self._unbind_click_callback()
        layer = self._click_callback_layer()
        if layer is None:
            return
        cbs = getattr(layer, "mouse_drag_callbacks", None)
        if cbs is None:
            return
        cb = left_click_only(self._make_click_adapter(self.handle_click))
        cbs.append(cb)
        self._click_callback = (layer, cb)

    def _unbind_click_callback(self) -> None:
        if self._click_callback is None:
            return
        layer, cb = self._click_callback
        cbs = getattr(layer, "mouse_drag_callbacks", None)
        if cbs is not None:
            try:
                cbs.remove(cb)
            except ValueError:
                pass
        self._click_callback = None

    def _make_click_adapter(self, inner: Callable[[float, float], None]) -> Callable:
        def adapter(layer, event):
            coord = layer.world_to_data(event.position)
            row = float(coord[-2])
            col = float(coord[-1])
            if self._enabled:
                inner(row, col)
                return
            if self._selection_click_handler is not None:
                self._selection_click_handler(
                    layer,
                    int(round(row)),
                    int(round(col)),
                )
                self.refresh_controls()

        return adapter

    def _annotator_text(self) -> str:
        return self._get_annotator().strip()

    def _annotator_error_message(self) -> str | None:
        annotator = self._annotator_text()
        if not annotator:
            return annotator_identity_instruction("annotating")
        problem = annotator_identity_problem(annotator)
        if problem is not None:
            return problem
        return None

    def _viewer_has_layer(self, layer) -> bool:
        return layer is not None

    def _click_callback_targets_layer(self, layer) -> bool:
        return self._click_callback is not None and same_layer(self._click_callback[0], layer)

    def _click_callback_needs_rebind(self) -> bool:
        layer = self._click_callback_layer()
        return layer is not None and (
            self._click_callback is None or not same_layer(self._click_callback[0], layer)
        )

    def _click_callback_layer(self):
        if self.placement_controller.current_mode is BasalPlacementMode.PLACING:
            return self._placement_layer()
        return self.state.layers.mask_layer

    def _placement_layer(self):
        """The layer a placement click lands on.

        The centrosome image where a channel carries a centrosome marker, so
        the point is put on the stain. Without one, the cilium mask: the
        points there are a cilium model's predictions of which end is the
        base, and a person correcting one clicks the end of the cilium.
        """

        if self._has_centrosome_channel():
            return self._basal_body_image_layer()
        return self.state.layers.mask_layer
