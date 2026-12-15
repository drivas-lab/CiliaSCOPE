"""Qt-free control-state policy for the parent-linking surface.

``link_controls_presentation_for`` takes the already-computed plain
predicates the section reads off live state and widgets and returns a
frozen per-control view of ``(enabled, visible, tooltip)`` plus the two
dynamic button labels. The section keeps every ``.setEnabled`` /
``.setText`` / ``.setToolTip`` / ``.setVisible`` call and feeds them from
this view, so the branchy tooltip cascade lives here as pure data rather
than inline in the widget. The per-control ``(enabled, visible, tooltip)``
view uses the shared :class:`WidgetControlState`; the Basal surface builds
the same triple from its own control set.
"""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope_napari.shared.review.control_state import WidgetControlState
from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint
from ciliascope.preferences.annotator_copy import annotator_identity_instruction

_MISSING_CILIUM_LAYER_EDIT_TEXT = "Find or draw cilia first."
_NO_LINKS_RECORDED_TEXT = "No links in this image."
_CLEAR_ALL_READY_TEXT = "Remove every link and suggestion in this image."
_PROXIMITY_FILTER_TOOLTIP = (
    "Cilia farther than this from every nucleus are left undecided."
)
_ACCEPT_FLAGGED_SUGGESTIONS_TOOLTIP = (
    "Accept every parent-link and orphan suggestion as a reviewed decision."
)
_NO_FLAGGED_SUGGESTIONS_TOOLTIP = "No suggestions."
_ANNOTATOR_IDENTITY_BULK_HINT = annotator_identity_instruction(
    "using bulk parent-review actions"
)
_REPREDICT_READY_TOOLTIP = (
    "Re-run nearest-nucleus prediction for every cilium without a human "
    "decision. Existing accepted links and orphans are preserved."
)
_REPREDICT_MISSING_NUCLEUS_TOOLTIP = "Find or draw nuclei first."
_REPREDICT_MISSING_CILIUM_TOOLTIP = "Find or draw cilia first."
_DISCARD_SUGGESTIONS_READY_TOOLTIP = (
    "Remove every machine parent-link suggestion. Accepted links and orphan "
    "decisions are kept."
)
_DISCARD_SUGGESTIONS_NONE_TOOLTIP = "No suggestions."


@dataclass(frozen=True)
class LinkControlInputs:
    has_prerequisites: bool
    enabled: bool
    annotator_present: bool
    annotator_valid: bool
    has_links_or_suggestions: bool
    has_cilium_layer: bool
    multiple_selected: bool
    selection_visible: bool
    selected_id_present: bool
    selected_id_live: bool
    can_clear_selected: bool
    has_unlinked: bool
    has_parent_review: bool
    has_acceptable_suggestions: bool
    has_suggestions: bool
    can_mark_orphan: bool
    orphan_target_present: bool
    pixel_size_plausibility_issue: str | None = None


@dataclass(frozen=True)
class LinkControlsView:
    clear_button: WidgetControlState
    mark_orphan_button: WidgetControlState
    mark_orphan_button_text: str
    clear_selected_link_button: WidgetControlState
    clear_selected_link_button_text: str
    assign_by_proximity_button: WidgetControlState
    discard_suggestions_button: WidgetControlState
    accept_remaining_button: WidgetControlState
    mark_remaining_as_orphans_button: WidgetControlState
    show_next_unlinked_button: WidgetControlState
    # The proximity filter spin's enabled state is read live off the
    # checkbox in the section; only the shared tooltip is policy here.
    proximity_filter_tooltip: str


def link_controls_presentation_for(inputs: LinkControlInputs) -> LinkControlsView:
    return LinkControlsView(
        clear_button=_clear_button_state(inputs),
        mark_orphan_button=_mark_orphan_button_state(inputs),
        mark_orphan_button_text=(
            "Mark selected orphans" if inputs.multiple_selected else "Mark orphan"
        ),
        clear_selected_link_button=_clear_selected_link_button_state(inputs),
        clear_selected_link_button_text=(
            "Clear selected links"
            if inputs.multiple_selected
            else "Clear selected link"
        ),
        assign_by_proximity_button=_assign_by_proximity_button_state(inputs),
        discard_suggestions_button=_discard_suggestions_button_state(inputs),
        accept_remaining_button=_accept_remaining_button_state(inputs),
        mark_remaining_as_orphans_button=_mark_remaining_as_orphans_button_state(inputs),
        show_next_unlinked_button=_show_next_unlinked_button_state(inputs),
        proximity_filter_tooltip=_PROXIMITY_FILTER_TOOLTIP,
    )


def _clear_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    # Orphan marks are made without a nucleus mask, so clearing them needs
    # only the cilium mask.
    enabled = inputs.has_links_or_suggestions and inputs.has_cilium_layer
    if not inputs.has_cilium_layer:
        tooltip = active_voice_hint(
            "edit links",
            _MISSING_CILIUM_LAYER_EDIT_TEXT,
        )
    elif inputs.has_links_or_suggestions:
        tooltip = _CLEAR_ALL_READY_TEXT
    else:
        tooltip = _NO_LINKS_RECORDED_TEXT
    return WidgetControlState(enabled=enabled, tooltip=tooltip)


def _mark_orphan_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    visible = inputs.selection_visible
    if not inputs.has_cilium_layer:
        tooltip = "Find or draw cilia first."
    elif inputs.multiple_selected and inputs.can_mark_orphan:
        tooltip = "Record each selected cilium as having no in-frame parent nucleus."
    elif inputs.multiple_selected:
        tooltip = (
            "Select only live cilium rows, and enter your real name in Settings, "
            "before marking selected orphans."
        )
    elif not inputs.orphan_target_present:
        tooltip = "Select a cilium first."
    elif not inputs.annotator_present:
        tooltip = annotator_identity_instruction("marking an orphan")
    elif not inputs.annotator_valid:
        tooltip = annotator_identity_instruction("marking an orphan")
    else:
        tooltip = "Record the selected cilium as having no in-frame parent nucleus."
    return WidgetControlState(
        enabled=inputs.can_mark_orphan,
        visible=visible,
        tooltip=tooltip,
    )


def _clear_selected_link_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    visible = inputs.can_clear_selected or inputs.multiple_selected
    if inputs.can_clear_selected and inputs.multiple_selected:
        tooltip = "Remove parent records or orphan suggestions for the selected rows."
    elif inputs.can_clear_selected:
        tooltip = (
            "Remove the parent record or orphan suggestion for the "
            "selected cilium and return it to the review queue."
        )
    elif inputs.multiple_selected:
        tooltip = "No parent records or orphan suggestions exist for the selected rows."
    elif not inputs.selected_id_present:
        tooltip = active_voice_hint(
            "clear the selected link",
            "Select a cilium or a review row first.",
        )
    else:
        tooltip = "No parent record or orphan suggestion exists for this cilium."
    return WidgetControlState(
        enabled=inputs.can_clear_selected,
        visible=visible,
        tooltip=tooltip,
    )


def _bulk_button_tooltips(inputs: LinkControlInputs) -> dict[str, str]:
    """Tooltips for the four bulk parent-review buttons by widget key.

    Mirrors the section's branch ladder over the cilium/nucleus
    prerequisites, the open-review state, and annotator validity.
    """

    keys = (
        "assign_by_proximity",
        "accept_remaining",
        "mark_remaining_as_orphans",
        "show_next_unlinked",
    )
    tooltips: dict[str, str] = {}
    accept_remaining_tooltip = (
        _ACCEPT_FLAGGED_SUGGESTIONS_TOOLTIP
        if inputs.has_acceptable_suggestions
        else _NO_FLAGGED_SUGGESTIONS_TOOLTIP
    )
    if not inputs.has_cilium_layer:
        tooltip = active_voice_hint(
            "use the parent-review tools",
            "Find or draw cilia first.",
        )
        for key in keys:
            tooltips[key] = tooltip
    elif not inputs.has_prerequisites:
        tooltips["assign_by_proximity"] = "Find or draw nuclei first."
        tooltips["accept_remaining"] = "Find or draw nuclei first."
        tooltips["mark_remaining_as_orphans"] = (
            "Record every cilium whose parent is not decided as an orphan "
            "(no in-frame parent nucleus)."
        )
        tooltips["show_next_unlinked"] = (
            "Center the next cilium with an open parent decision. Create "
            "the nucleus label layer before assigning a parent."
        )
    elif not inputs.has_unlinked and inputs.has_parent_review:
        tooltips["assign_by_proximity"] = (
            "Every cilium has a parent record; review proximity "
            "suggestions by clicking each cilium and nucleus."
        )
        tooltips["accept_remaining"] = accept_remaining_tooltip
        tooltips["mark_remaining_as_orphans"] = (
            "Every cilium has a parent record; clear or review proximity "
            "suggestions before marking additional orphans."
        )
        tooltips["show_next_unlinked"] = (
            "Center the next cilium with an open parent decision."
        )
    elif not inputs.has_parent_review:
        # No genuinely-open cilia remain. Suggestions are not "open", but they
        # are not accepted truth either: when any are pending, the state is
        # "ready to accept", not "every cilium decided".
        if inputs.has_acceptable_suggestions:
            tooltip = (
                "Proximity suggestions are ready; accept all suggested or "
                "review each by clicking a cilium and a nucleus."
            )
            tooltips["accept_remaining"] = _ACCEPT_FLAGGED_SUGGESTIONS_TOOLTIP
        else:
            tooltip = "Every cilium has an accepted parent or orphan decision."
            tooltips["accept_remaining"] = _NO_FLAGGED_SUGGESTIONS_TOOLTIP
        tooltips["assign_by_proximity"] = tooltip
        tooltips["mark_remaining_as_orphans"] = tooltip
        tooltips["show_next_unlinked"] = tooltip
    elif not inputs.annotator_valid:
        tooltip = _ANNOTATOR_IDENTITY_BULK_HINT
        tooltips["assign_by_proximity"] = tooltip
        tooltips["accept_remaining"] = tooltip
        tooltips["mark_remaining_as_orphans"] = tooltip
        tooltips["show_next_unlinked"] = (
            "Center the next cilium with an open parent decision."
        )
    else:
        tooltips["assign_by_proximity"] = (
            "Assign every cilium whose parent is not decided to its nearest nucleus "
            "mask support. Links are proximity suggestions until "
            "accepted or replaced by clicking a cilium and a nucleus."
        )
        tooltips["accept_remaining"] = accept_remaining_tooltip
        tooltips["mark_remaining_as_orphans"] = (
            "Record every cilium whose parent is not decided as an orphan "
            "(no in-frame parent nucleus)."
        )
        tooltips["show_next_unlinked"] = (
            "Center the next cilium with an open parent decision."
        )
    return tooltips


def _bulk_button_reason(inputs: LinkControlInputs, key: str, *, prerequisite_met: bool) -> str:
    """Reason for a disabled bulk parent-review button, binding cause first.

    The ladder in ``_bulk_button_tooltips`` describes the workflow state and
    can land on an action-description string even when a button is disabled
    purely because no annotator identity has been entered: the live cause an
    annotator hits when every cilium already carries a flagged suggestion.
    Annotator identity gates all three bulk actions, so once the button's own
    prerequisite is met an invalid annotator is the binding reason and must be
    the one the disabled button's tooltip gives.
    """

    if prerequisite_met and not inputs.annotator_valid:
        return _ANNOTATOR_IDENTITY_BULK_HINT
    return _bulk_button_tooltips(inputs)[key]


def _assign_by_proximity_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    # Repredict writes machine suggestions, not human decisions, so it
    # needs neither annotator identity nor an undecided cilium: the
    # action re-runs prediction over every cilium without a human
    # decision and refreshes existing suggestions in place.
    enabled = inputs.has_prerequisites and inputs.pixel_size_plausibility_issue is None
    if inputs.has_prerequisites:
        tooltip = inputs.pixel_size_plausibility_issue or _REPREDICT_READY_TOOLTIP
    elif not inputs.has_cilium_layer:
        tooltip = _REPREDICT_MISSING_CILIUM_TOOLTIP
    else:
        tooltip = _REPREDICT_MISSING_NUCLEUS_TOOLTIP
    return WidgetControlState(enabled=enabled, tooltip=tooltip)


def _discard_suggestions_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    return WidgetControlState(
        enabled=inputs.has_suggestions,
        tooltip=(
            _DISCARD_SUGGESTIONS_READY_TOOLTIP
            if inputs.has_suggestions
            else _DISCARD_SUGGESTIONS_NONE_TOOLTIP
        ),
    )


def _accept_remaining_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    enabled = (
        inputs.has_prerequisites
        and inputs.annotator_valid
        and inputs.has_acceptable_suggestions
    )
    return WidgetControlState(
        enabled=enabled,
        tooltip=_bulk_button_reason(
            inputs, "accept_remaining", prerequisite_met=inputs.has_prerequisites
        ),
    )


def _mark_remaining_as_orphans_button_state(
    inputs: LinkControlInputs,
) -> WidgetControlState:
    enabled = inputs.has_cilium_layer and inputs.annotator_valid and inputs.has_unlinked
    return WidgetControlState(
        enabled=enabled,
        tooltip=_bulk_button_reason(
            inputs, "mark_remaining_as_orphans", prerequisite_met=inputs.has_cilium_layer
        ),
    )


def _show_next_unlinked_button_state(inputs: LinkControlInputs) -> WidgetControlState:
    enabled = inputs.has_cilium_layer and inputs.has_parent_review
    return WidgetControlState(
        enabled=enabled,
        tooltip=_bulk_button_tooltips(inputs)["show_next_unlinked"],
    )
