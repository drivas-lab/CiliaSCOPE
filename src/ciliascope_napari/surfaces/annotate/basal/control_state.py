"""Qt-free control-state policy for the Basal bodies surface."""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope_napari.shared.review.control_state import WidgetControlState
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope_napari.shared.copy.main_mask_condition import main_mask_not_per_cilium
from ciliascope.preferences.annotator_copy import annotator_identity_instruction

MISSING_CILIUM_MASK_TEXT = "Create or load a cilium mask first."


def missing_cilium_schema_text(schema_id: str | None) -> str:
    """Why no basal body can be placed on an image whose main mask has no label per cilium.

    A basal body is recorded for one cilium, by its label, so placing one
    needs a main mask that gives each cilium its own label. The sentence
    names what the main mask holds instead (nuclei, or every cilium under
    one value).
    """

    return (
        "Basal bodies are placed on single cilia, and this image's main mask "
        f"{main_mask_not_per_cilium(schema_id)}, so none can be placed on it."
    )
# A channel carries a centrosome marker, but its image is not among the
# canvas layers (closed in the viewer, or not opened with the image).
CENTROSOME_CHANNEL_NOT_OPEN = (
    "The centrosome channel is not open on the canvas; reopen the image "
    "on the Load images tab."
)
# Without a centrosome channel a point is placed on the cilium mask: the
# points there are a cilium model's predictions of the base end.
_PLACE_READY_ON_CILIUM_TOOLTIP = "Then click the base end of the selected cilium."
_PLACE_ARMED_ON_CILIUM_TOOLTIP = "Click the base of the cilium on the image."
_SUGGEST_READY_TOOLTIP = "Suggest a base point for each cilium from the centrosome channel."
_DISCARD_SUGGESTIONS_READY_TOOLTIP = (
    "Remove every suggested basal-body point, keeping placed points and "
    "not-visible decisions."
)
_DISCARD_SUGGESTIONS_NONE_TOOLTIP = "No suggestions."
_PLACE_READY_TOOLTIP = "Then click the selected cilium's basal body on the image."
_PLACE_ARMED_TOOLTIP = "Click the basal body of the selected cilium on the image."
_ANNOTATOR_REQUIRED_TOOLTIP = annotator_identity_instruction("annotating")
_ANNOTATOR_INVALID_PLACE_TOOLTIP = annotator_identity_instruction(
    "placing a basal-body point"
)
_ANNOTATOR_INVALID_ANNOTATE_TOOLTIP = annotator_identity_instruction("annotating")
_ANNOTATOR_INVALID_ACCEPT_TOOLTIP = annotator_identity_instruction(
    "accepting a suggestion"
)
_ANNOTATOR_INVALID_ACCEPT_REMAINING_TOOLTIP = annotator_identity_instruction(
    "accepting suggestions"
)


@dataclass(frozen=True)
class BasalControlInputs:
    has_roles: bool
    has_mask: bool
    has_cilium_schema: bool
    has_records: bool
    run_active: bool
    run_abandon_results: bool
    suggestion_blocker: str | None
    selected_cilium_id: int | None
    placing: bool
    annotator_present: bool
    annotator_valid: bool
    placement_layer_available: bool
    missing_channel_reason: str
    selected_has_acceptable_prediction: bool = False
    has_acceptable_predictions: bool = False
    has_suggestions: bool = False
    suggestion_pass_ran: bool = False
    selected_has_record: bool = False
    unassigned_count: int = 0
    needs_review_present: bool = False
    # The schema of the image's main mask, named when it gives no label per
    # cilium (see ``missing_cilium_schema_text``).
    primary_schema_id: str | None = None
    # Whether the image has a centrosome stain to place a point on. Review is
    # open without one; a point is then placed on the cilium mask, at the
    # cilium's base end.
    has_centrosome_channel: bool = True


@dataclass(frozen=True)
class BasalControlPresentation:
    group: WidgetControlState
    suggest_button: WidgetControlState
    discard_suggestions_button: WidgetControlState
    place_button: WidgetControlState
    clear_all_button: WidgetControlState
    mark_absent_button: WidgetControlState
    accept_suggestion_button: WidgetControlState
    accept_remaining_button: WidgetControlState
    clear_selected_button: WidgetControlState
    show_next_unreviewed_button: WidgetControlState
    mark_all_unassigned_button: WidgetControlState


def basal_control_presentation_for(
    inputs: BasalControlInputs,
) -> BasalControlPresentation:
    has_prerequisites = (
        inputs.has_roles and inputs.has_cilium_schema and inputs.has_mask
    )
    selected = inputs.selected_cilium_id is not None
    annotator_ready = inputs.annotator_present and inputs.annotator_valid

    return BasalControlPresentation(
        group=_group_state(inputs),
        suggest_button=_suggest_state(inputs),
        discard_suggestions_button=_discard_suggestions_state(inputs),
        place_button=_place_state(
            inputs=inputs,
            has_prerequisites=has_prerequisites,
            selected=selected,
            annotator_ready=annotator_ready,
        ),
        clear_all_button=_clear_all_state(inputs),
        mark_absent_button=_mark_absent_state(
            inputs=inputs,
            selected=selected,
            annotator_ready=annotator_ready,
        ),
        accept_suggestion_button=_accept_selected_state(
            inputs=inputs,
            selected=selected,
            annotator_ready=annotator_ready,
        ),
        accept_remaining_button=_accept_remaining_state(
            inputs=inputs,
            has_prerequisites=has_prerequisites,
            selected=selected,
            annotator_ready=annotator_ready,
        ),
        clear_selected_button=_clear_selected_state(inputs),
        show_next_unreviewed_button=_show_next_unreviewed_state(
            inputs=inputs,
            has_prerequisites=has_prerequisites,
            selected=selected,
        ),
        mark_all_unassigned_button=_mark_all_unassigned_state(
            inputs=inputs,
            has_prerequisites=has_prerequisites,
            annotator_ready=annotator_ready,
        ),
    )


def _group_state(inputs: BasalControlInputs) -> WidgetControlState:
    if not inputs.has_roles:
        return WidgetControlState(enabled=False, tooltip=inputs.missing_channel_reason)
    if not inputs.has_cilium_schema:
        return WidgetControlState(enabled=False, tooltip=missing_cilium_schema_text(inputs.primary_schema_id))
    return WidgetControlState(enabled=True)


def _suggest_state(inputs: BasalControlInputs) -> WidgetControlState:
    if inputs.run_active:
        if inputs.run_abandon_results:
            return WidgetControlState(
                enabled=False,
                tooltip="Previous basal-body suggestion is still cancelling.",
            )
        return WidgetControlState(
            enabled=False,
            tooltip="Basal-body suggestion is already running.",
        )
    if inputs.suggestion_blocker is None:
        return WidgetControlState(enabled=True, tooltip=_SUGGEST_READY_TOOLTIP)
    return WidgetControlState(
        enabled=False,
        tooltip=active_voice_hint("suggest basal bodies", inputs.suggestion_blocker),
    )


def _discard_suggestions_state(inputs: BasalControlInputs) -> WidgetControlState:
    # Discard removes only the machine suggestion tier; it needs no
    # annotator identity because it touches no human decision. It enables
    # whenever any predicted point is present to remove.
    return WidgetControlState(
        enabled=inputs.has_suggestions,
        tooltip=(
            _DISCARD_SUGGESTIONS_READY_TOOLTIP
            if inputs.has_suggestions
            else _DISCARD_SUGGESTIONS_NONE_TOOLTIP
        ),
    )


def _place_state(
    *,
    inputs: BasalControlInputs,
    has_prerequisites: bool,
    selected: bool,
    annotator_ready: bool,
) -> WidgetControlState:
    enabled = (
        has_prerequisites
        and selected
        and annotator_ready
        and inputs.placement_layer_available
        and not inputs.placing
    )
    if not has_prerequisites or not selected:
        return WidgetControlState(
            enabled=False,
            tooltip=active_voice_hint(
                "place a basal-body point",
                _unselected_hint(inputs),
            ),
        )
    if not inputs.annotator_present:
        return WidgetControlState(enabled=False, tooltip=_ANNOTATOR_REQUIRED_TOOLTIP)
    if not inputs.annotator_valid:
        return WidgetControlState(enabled=False, tooltip=_ANNOTATOR_INVALID_PLACE_TOOLTIP)
    if inputs.placing:
        return WidgetControlState(
            enabled=False,
            tooltip=(
                _PLACE_ARMED_TOOLTIP
                if inputs.has_centrosome_channel
                else _PLACE_ARMED_ON_CILIUM_TOOLTIP
            ),
        )
    if not inputs.placement_layer_available:
        return WidgetControlState(
            enabled=False,
            tooltip=CENTROSOME_CHANNEL_NOT_OPEN,
        )
    return WidgetControlState(
        enabled=enabled,
        tooltip=(
            _PLACE_READY_TOOLTIP
            if inputs.has_centrosome_channel
            else _PLACE_READY_ON_CILIUM_TOOLTIP
        ),
    )


def _clear_all_state(inputs: BasalControlInputs) -> WidgetControlState:
    enabled = inputs.has_roles and inputs.has_cilium_schema and inputs.has_records
    if not inputs.has_roles:
        tooltip = active_voice_hint(
            "clear basal-body records",
            inputs.missing_channel_reason,
        )
    elif not inputs.has_cilium_schema:
        tooltip = active_voice_hint(
            "clear basal-body records",
            missing_cilium_schema_text(inputs.primary_schema_id),
        )
    elif inputs.has_records:
        tooltip = "Remove every basal-body point and decision in this image."
    else:
        tooltip = "No basal-body points in this image."
    return WidgetControlState(
        enabled=enabled,
        visible=inputs.has_records,
        tooltip=tooltip,
    )


def _mark_absent_state(
    *,
    inputs: BasalControlInputs,
    selected: bool,
    annotator_ready: bool,
) -> WidgetControlState:
    enabled = selected and annotator_ready
    if not selected:
        tooltip = _unselected_hint(inputs)
    elif not inputs.annotator_present:
        tooltip = _ANNOTATOR_REQUIRED_TOOLTIP
    elif not inputs.annotator_valid:
        tooltip = _ANNOTATOR_INVALID_ANNOTATE_TOOLTIP
    else:
        tooltip = (
            "Mark the selected cilium's basal body as not visible (out of frame, "
            "absent, or signal present but not confidently assignable to one point)."
        )
    return WidgetControlState(enabled=enabled, tooltip=tooltip)


def _accept_selected_state(
    *,
    inputs: BasalControlInputs,
    selected: bool,
    annotator_ready: bool,
) -> WidgetControlState:
    enabled = selected and annotator_ready and inputs.selected_has_acceptable_prediction
    if not selected:
        tooltip = _unselected_hint(inputs)
    elif not inputs.annotator_present:
        tooltip = _ANNOTATOR_REQUIRED_TOOLTIP
    elif not inputs.annotator_valid:
        tooltip = _ANNOTATOR_INVALID_ACCEPT_TOOLTIP
    elif inputs.selected_has_acceptable_prediction:
        tooltip = "Keep the magenta suggested point as reviewed."
    else:
        tooltip = "This cilium has no magenta suggested point."
    return WidgetControlState(
        enabled=enabled,
        visible=enabled,
        tooltip=tooltip,
    )


def _accept_remaining_state(
    *,
    inputs: BasalControlInputs,
    has_prerequisites: bool,
    selected: bool,
    annotator_ready: bool,
) -> WidgetControlState:
    enabled = has_prerequisites and annotator_ready and inputs.has_acceptable_predictions
    if not selected:
        # No cilium selected: prediction-availability gates the message
        # before annotator identity.
        if not inputs.has_acceptable_predictions:
            tooltip = "No predicted basal-body points are available to accept."
        elif not inputs.annotator_present:
            tooltip = _ANNOTATOR_REQUIRED_TOOLTIP
        elif not inputs.annotator_valid:
            tooltip = _ANNOTATOR_INVALID_ACCEPT_REMAINING_TOOLTIP
        else:
            tooltip = (
                "Accept every remaining predicted basal-body point as a "
                "human annotation."
            )
    elif not inputs.annotator_present:
        tooltip = _ANNOTATOR_REQUIRED_TOOLTIP
    elif not inputs.annotator_valid:
        tooltip = _ANNOTATOR_INVALID_ACCEPT_REMAINING_TOOLTIP
    elif enabled:
        tooltip = "Accept every remaining predicted basal-body point as a human annotation."
    else:
        tooltip = "No predicted basal-body points are available to accept."
    return WidgetControlState(
        enabled=enabled,
        visible=enabled,
        tooltip=tooltip,
    )


def _clear_selected_state(inputs: BasalControlInputs) -> WidgetControlState:
    selected = inputs.selected_cilium_id is not None
    enabled = selected and inputs.selected_has_record
    if not selected:
        tooltip = _unselected_hint(inputs)
    elif enabled:
        tooltip = "Remove the basal-body record for the selected cilium."
    else:
        tooltip = "No basal-body record to clear for the selected cilium."
    return WidgetControlState(enabled=enabled, visible=enabled, tooltip=tooltip)


def _show_next_unreviewed_state(
    *,
    inputs: BasalControlInputs,
    has_prerequisites: bool,
    selected: bool,
) -> WidgetControlState:
    nav_ready = has_prerequisites and inputs.needs_review_present
    if not has_prerequisites:
        tooltip = _unselected_hint(inputs)
    elif nav_ready:
        tooltip = "Center the next cilium that needs basal-body review."
    else:
        tooltip = "Every cilium has a reviewed basal-body decision."
    return WidgetControlState(enabled=nav_ready, tooltip=tooltip)


def _mark_all_unassigned_state(
    *,
    inputs: BasalControlInputs,
    has_prerequisites: bool,
    annotator_ready: bool,
) -> WidgetControlState:
    # Bulk-absent is allowed only after the predictor has had its chance: a
    # suggestion pass must have completed for this sample, so the annotator
    # cannot sweep every cilium not-visible before any prediction runs. A
    # reopened package that already carried basal records sets the flag on
    # rehydrate, so this gate keys purely on the pass having run; a single
    # manually placed point does not unlock the sweep.
    enabled = (
        has_prerequisites
        and annotator_ready
        and inputs.suggestion_pass_ran
        and inputs.unassigned_count > 0
    )
    # The bulk-absent path stays visible even when it is not actionable: a
    # button that vanishes when disabled cannot be discovered, so the
    # annotator never learns the path exists. The disabled state names the
    # binding cause in active voice instead of leaving a silent control.
    if not has_prerequisites:
        tooltip = _unselected_hint(inputs)
    elif not inputs.annotator_present:
        tooltip = _ANNOTATOR_REQUIRED_TOOLTIP
    elif not inputs.annotator_valid:
        tooltip = _ANNOTATOR_INVALID_ANNOTATE_TOOLTIP
    elif not inputs.suggestion_pass_ran:
        tooltip = (
            "Suggest points first, then mark the remaining cilia not visible."
        )
    elif inputs.unassigned_count == 0 and inputs.has_suggestions:
        # Only cilia with no record at all are swept; a predicted point is
        # reviewed one by one, never marked not visible in bulk.
        tooltip = (
            "Every cilium has a predicted point or a decision, so none is left "
            "to mark. Review each predicted point: accept it, move it, or mark "
            "its basal body not visible."
        )
    elif inputs.unassigned_count == 0:
        tooltip = "Every cilium already has a basal-body decision."
    else:
        tooltip = (
            f"Mark all {inputs.unassigned_count} unassigned cilia as having "
            "their basal body not visible."
        )
    return WidgetControlState(enabled=enabled, visible=True, tooltip=tooltip)


def _unselected_hint(inputs: BasalControlInputs) -> str:
    if inputs.has_roles and inputs.has_mask and inputs.has_cilium_schema:
        return "Select a cilium first."
    if not inputs.has_roles:
        return inputs.missing_channel_reason
    if not inputs.has_mask:
        return MISSING_CILIUM_MASK_TEXT
    return missing_cilium_schema_text(inputs.primary_schema_id)
