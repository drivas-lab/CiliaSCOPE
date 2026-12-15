"""Qt-free Find objects presentation state."""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope_napari.shared.copy.disabled_hint_voice import active_voice_hint


@dataclass(frozen=True)
class RunActionButtonState:
    """Renderable state for a Find objects action button."""

    text: str
    enabled: bool
    tooltip: str
    # What the status line under the button shows while no run result is
    # on it: an empty string clears it, ``None`` leaves it as it is.
    ready_message: str | None


@dataclass(frozen=True)
class RunCancelButtonState:
    """Renderable state for a Find objects cancel button."""

    text: str
    enabled: bool
    tooltip: str | None
    visible: bool


@dataclass(frozen=True)
class RunEmptyStateBannerState:
    """Renderable state for the Find objects empty-state banner."""

    banner_visible: bool
    segmentation_groups_visible: bool
    title: str
    reason: str
    action_text: str
    action_enabled: bool
    action_tooltip: str


@dataclass(frozen=True)
class RunFailureDetailsPanelState:
    """Renderable state for a structured failure details panel."""

    button_visible: bool | None
    button_checked: bool | None
    button_text: str | None
    panel_visible: bool | None
    panel_text: str | None


@dataclass(frozen=True)
class RunWarningDetailsButtonState:
    """Renderable state for a status-label warning details button."""

    visible: bool
    enabled: bool
    text: str
    tooltip: str


def present_nucleus_run_action(
    *,
    is_update: bool,
    is_running: bool,
    blocker: str | None,
    refresh_tooltip: str,
) -> RunActionButtonState:
    """Return the user-visible state for the nucleus run action."""

    text = "Find nuclei again" if is_update else "Find nuclei"
    if is_running:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Nuclei are being found.",
            ready_message=None,
        )
    if blocker is None:
        tooltip = refresh_tooltip if is_update else "Run the selected nucleus model."
        return RunActionButtonState(
            text=text,
            enabled=True,
            tooltip=tooltip,
            ready_message="",
        )
    # The blocked button's tooltip carries the reason; the status line is
    # left empty for the outcome of a run.
    action = "find nuclei again" if is_update else "find nuclei"
    return RunActionButtonState(
        text=text,
        enabled=False,
        tooltip=active_voice_hint(action, blocker),
        ready_message="",
    )


def present_cilium_run_action(
    *,
    is_update: bool,
    is_running: bool,
    blocker: str | None,
    refresh_tooltip: str,
    recorded_profile_warning: str | None,
    nucleus_mismatch_note: str | None = None,
    stain_caveat: str | None = None,
) -> RunActionButtonState:
    """Return the user-visible state for the cilium run action.

    ``nucleus_mismatch_note`` names the nucleus model a conditioned cilium
    model was trained with when another one is selected. The run is allowed
    and the button stays enabled; the note is the button's tooltip.

    ``stain_caveat`` says that the model reads a cilium stain other than the
    one it was trained on and that its accuracy there is not characterized.
    The run is allowed; the sentence is shown on the status line and ends
    the tooltip, so it is read before the click.
    """

    text = "Find cilia again" if is_update else "Find cilia"
    if is_running:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Cilia are being found.",
            ready_message=None,
        )
    if blocker is None:
        tooltip = (
            refresh_tooltip
            if is_update
            else "Run the selected cilia model on the nucleus and cilium channels."
        )
        tooltip = _append_tooltip_sentence(tooltip, recorded_profile_warning)
        tooltip = _append_tooltip_sentence(tooltip, nucleus_mismatch_note)
        caveat = (stain_caveat or "").strip() or None
        tooltip = _append_tooltip_sentence(tooltip, caveat)
        return RunActionButtonState(
            text=text,
            enabled=True,
            tooltip=tooltip,
            ready_message=caveat or "",
        )
    # The blocked button's tooltip carries the reason; the status line is
    # left empty for the outcome of a run.
    action = "find cilia again" if is_update else "find cilia"
    return RunActionButtonState(
        text=text,
        enabled=False,
        tooltip=active_voice_hint(action, blocker),
        ready_message="",
    )


def present_nucleus_replace_action(
    *,
    is_running: bool,
    blocker: str | None,
    has_mask_layer: bool,
) -> RunActionButtonState:
    """Return the user-visible state for the nucleus replace action."""

    text = "Discard and find nuclei again"
    if is_running:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Nuclei are being found.",
            ready_message=None,
        )
    if blocker is not None:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip=blocker,
            ready_message=None,
        )
    if not has_mask_layer:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Create or find nuclei before discarding the current mask.",
            ready_message=None,
        )
    return RunActionButtonState(
        text=text,
        enabled=True,
        tooltip="Clears nucleus edits and parent-link review.",
        ready_message=None,
    )


def present_cilium_replace_action(
    *,
    is_running: bool,
    blocker: str | None,
    has_mask_layer: bool,
    downstream_records_present: bool,
) -> RunActionButtonState:
    """Return the user-visible state for the cilium replace action."""

    text = "Discard and find cilia again"
    if is_running:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Cilia are being found.",
            ready_message=None,
        )
    if blocker is not None:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip=blocker,
            ready_message=None,
        )
    if not has_mask_layer:
        return RunActionButtonState(
            text=text,
            enabled=False,
            tooltip="Create or find cilia before discarding the current mask.",
            ready_message=None,
        )
    tooltip = (
        "Clears cilium edits; records for changed cilia are cleared."
        if downstream_records_present
        else "Clears cilium edits and writes a fresh mask."
    )
    return RunActionButtonState(
        text=text,
        enabled=True,
        tooltip=tooltip,
        ready_message=None,
    )


def present_nucleus_cancel_action(
    *,
    visible: bool,
    cancelling: bool,
) -> RunCancelButtonState:
    """Return the user-visible state for the nucleus cancel action."""

    return _present_cancel_action(
        visible=visible,
        cancelling=cancelling,
    )


def present_cilium_cancel_action(
    *,
    visible: bool,
    cancelling: bool,
) -> RunCancelButtonState:
    """Return the user-visible state for the cilium cancel action."""

    return _present_cancel_action(
        visible=visible,
        cancelling=cancelling,
    )


def present_run_empty_state(*, sample_loaded: bool) -> RunEmptyStateBannerState:
    """The Find objects banner: a door to loading while nothing is on the
    canvas, and out of the way once an image is loaded, when the Find block
    leads whatever the masks' state."""

    if not sample_loaded:
        return RunEmptyStateBannerState(
            banner_visible=True,
            segmentation_groups_visible=False,
            title="No image open",
            reason="",
            action_text="Open images",
            action_enabled=True,
            action_tooltip="",
        )
    return RunEmptyStateBannerState(
        banner_visible=False,
        segmentation_groups_visible=True,
        title="",
        reason="",
        action_text="",
        action_enabled=False,
        action_tooltip="",
    )


def present_failure_details_populated(
    *,
    report: object,
    log_directory: str,
) -> RunFailureDetailsPanelState:
    """Return state for a populated structured-failure details panel."""

    return RunFailureDetailsPanelState(
        button_visible=True,
        button_checked=None,
        button_text=None,
        panel_visible=None,
        panel_text=_format_failure_details(
            detail_message=str(getattr(report, "detail_message")),
            log_directory=log_directory,
        ),
    )


def present_failure_details_cleared() -> RunFailureDetailsPanelState:
    """Return state for a cleared structured-failure details panel."""

    return RunFailureDetailsPanelState(
        button_visible=False,
        button_checked=False,
        button_text="Show details",
        panel_visible=False,
        panel_text="",
    )


def present_failure_details_toggled(checked: bool) -> RunFailureDetailsPanelState:
    """Return state for the details expander toggle."""

    return RunFailureDetailsPanelState(
        button_visible=None,
        button_checked=None,
        button_text="Hide details" if checked else "Show details",
        panel_visible=checked,
        panel_text=None,
    )


def present_warning_details_button(
    *,
    details: str,
    button_text: str = "Details",
) -> RunWarningDetailsButtonState:
    """Return state for the warning/details message button."""

    if details:
        return RunWarningDetailsButtonState(
            visible=True,
            enabled=True,
            text=button_text,
            tooltip=details,
        )
    return RunWarningDetailsButtonState(
        visible=False,
        enabled=False,
        text="Details",
        tooltip="",
    )


def _append_tooltip_sentence(base: str, suffix: str | None) -> str:
    cleaned_suffix = (suffix or "").strip()
    if not cleaned_suffix:
        return base
    return f"{base} {cleaned_suffix}"


def _present_cancel_action(
    *,
    visible: bool,
    cancelling: bool,
) -> RunCancelButtonState:
    if cancelling:
        return RunCancelButtonState(
            text="Cancelling…",
            enabled=False,
            tooltip=None,
            visible=visible,
        )
    if visible:
        return RunCancelButtonState(
            text="Cancel",
            enabled=True,
            tooltip="Stop. Your masks are not changed.",
            visible=True,
        )
    return RunCancelButtonState(
        text="Cancel",
        enabled=True,
        tooltip=None,
        visible=False,
    )


def _format_failure_details(
    *,
    detail_message: str,
    log_directory: str,
) -> str:
    """The failure's own message and the folder holding its log.

    The failure's kind and exception type are in that log.
    """

    if not log_directory:
        return detail_message
    return f"{detail_message}\n\nLog folder: {log_directory}"
