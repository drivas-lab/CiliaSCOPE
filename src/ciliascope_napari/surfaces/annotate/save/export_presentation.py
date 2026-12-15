"""Qt-free Save-tab presentation state."""

from __future__ import annotations
import re

from dataclasses import dataclass
from typing import Literal

from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names


UnfinalizeStage = Literal["idle", "confirming_primary", "confirming_exported"]
UnfinalizeConfirmKind = Literal["primary", "exported"]


# Unfinalize changes nothing on the canvas or in the working copy, so the
# question names only what it does to the image's place in the training set.
_UNFINALIZE_PRIMARY_TEXT = "Remove this image from the training set? A backup is kept."

# The words on the buttons that add an image to the training set (by writing
# its sample package) and take it out again.
FINALIZE_BUTTON_TEXT = "Finalize"
UNFINALIZE_BUTTON_TEXT = "Unfinalize"
UPDATE_BUTTON_TEXT = "Update"
# What a person reads, on the Finalize button and the line under it, when
# something stands in the way of finalizing.
CANT_FINALIZE = "Can't finalize"
CREATE_CILIUM_MASK_TEXT = "Create an empty cilium mask"
# Said by every control an Unfinalize in progress turns off.
UNFINALIZE_RUNNING_TOOLTIP = "Wait for the current Unfinalize operation to finish."

_UNFINALIZE_EXPORTED_TEXT = "This image was already exported. Unfinalize anyway?"


@dataclass(frozen=True)
class ExportFinalizeActionState:
    """Renderable state for the Save-tab finalization action."""

    button_text: str
    button_enabled: bool
    button_visible: bool
    button_tooltip: str
    status_text: str
    gate_row_visible: bool


@dataclass(frozen=True)
class ExportInlineActionState:
    """Renderable state for a Save-tab inline corrective action."""

    visible: bool
    text: str
    tooltip: str


@dataclass(frozen=True)
class ExportUnfinalizeActionState:
    """Renderable state for the Save-tab unfinalize action.

    The state machine has three stages: idle (button shown), confirming_primary
    (in-panel confirm row asking to archive the finalized package), and
    confirming_exported (second-stage warning shown after the underlying
    recovery-store unfinalize raises UnfinalizeRequiresExportedAcknowledgment).
    """

    button_visible: bool
    confirm_row_visible: bool
    confirm_text: str
    confirm_kind: UnfinalizeConfirmKind


def present_unfinalize_action(
    *,
    finalized_package_exists: bool,
    stage: UnfinalizeStage,
) -> ExportUnfinalizeActionState:
    """Return the Save-tab unfinalize button and confirm-row state."""

    if not finalized_package_exists:
        return ExportUnfinalizeActionState(
            button_visible=False,
            confirm_row_visible=False,
            confirm_text="",
            confirm_kind="primary",
        )

    if stage == "confirming_primary":
        return ExportUnfinalizeActionState(
            button_visible=False,
            confirm_row_visible=True,
            confirm_text=_UNFINALIZE_PRIMARY_TEXT,
            confirm_kind="primary",
        )

    if stage == "confirming_exported":
        return ExportUnfinalizeActionState(
            button_visible=False,
            confirm_row_visible=True,
            confirm_text=_UNFINALIZE_EXPORTED_TEXT,
            confirm_kind="exported",
        )

    return ExportUnfinalizeActionState(
        button_visible=True,
        confirm_row_visible=False,
        confirm_text="",
        confirm_kind="primary",
    )


# A blocker ends with where it is resolved, in parentheses: "(Load images tab)"
# for a tab, "(Masks › Parent links)" for a section of the Masks tab.
_PLACE_SUFFIX = re.compile(
    r" \((?:(?P<tab>(?:Load images|Masks|Find objects|Measure|Settings) tab)"
    r"|Masks › (?P<section>[^()]*))\)$"
)


def _blocker_in_words(message: str) -> str:
    """One blocker as a clause: its place in words instead of in parentheses."""

    text = message.strip().rstrip(".")
    match = _PLACE_SUFFIX.search(text)
    if match is None:
        return text
    head = text[: match.start()]
    if match.group("section") is not None:
        return f"{head} under {match.group('section')} on the Masks tab"
    return f"{head} on the {match.group('tab')}"


def finalize_declined_status(blocker: str) -> str:
    """What the Save section says when Finalize stops on ``blocker``.

    ``blocker`` is one blocker as the Save section lists it, or a sentence of
    its own; the status names it, with where it is resolved in words, and
    ends in one full stop.
    """

    clause = _blocker_in_words(blocker)
    return f"{CANT_FINALIZE}: {clause[:1].lower() + clause[1:]}."


def finalize_blocked_tooltip(blocker_text: str) -> str:
    """The disabled Finalize button's tooltip: what stands in the way, in sentences.

    ``blocker_text`` holds one blocker per line, as the Save section lists them.
    """

    steps = [_blocker_in_words(line) for line in blocker_text.splitlines() if line.strip()]
    if not steps:
        return f"{CANT_FINALIZE} this image yet."
    if len(steps) == 1:
        return f"{CANT_FINALIZE}: {steps[0]}."
    return f"{CANT_FINALIZE}:\n" + some_names(
        (f"- {step}." for step in steps), shown=TOOLTIP_NAMES_SHOWN, separator="\n"
    )


def present_finalize_action(
    *,
    can_export: bool,
    blocker_tooltip: str,
    target_package_exists: bool,
    package_current: bool,
) -> ExportFinalizeActionState:
    """Return the user-visible finalization button and gate-row state.

    Before Finalize is pressed the status row is empty and hidden: the line
    above the button says whether the image is ready or finalized, and the
    button's own words say which action it takes (finalize or update). An
    image whose package is up to date has no Finalize button: the line says
    it is finalized and Unfinalize is the one action left. The row is shown
    for what a press produces: progress, a failure, a refusal.
    """

    if not can_export:
        return ExportFinalizeActionState(
            button_text=FINALIZE_BUTTON_TEXT,
            button_enabled=False,
            button_visible=True,
            button_tooltip=finalize_blocked_tooltip(blocker_tooltip),
            status_text="",
            gate_row_visible=False,
        )

    if not target_package_exists:
        return ExportFinalizeActionState(
            button_text=FINALIZE_BUTTON_TEXT,
            button_enabled=True,
            button_visible=True,
            button_tooltip="Add this image to the training set.",
            status_text="",
            gate_row_visible=False,
        )

    if package_current:
        return ExportFinalizeActionState(
            button_text=FINALIZE_BUTTON_TEXT,
            button_enabled=False,
            button_visible=False,
            button_tooltip="",
            status_text="",
            gate_row_visible=False,
        )

    return ExportFinalizeActionState(
        button_text=UPDATE_BUTTON_TEXT,
        button_enabled=True,
        button_visible=True,
        button_tooltip="Replace the finalized version with this one; the old one is kept as a backup.",
        status_text="",
        gate_row_visible=False,
    )


def present_inline_create_mask_action(
    *,
    can_create_mask: bool,
    needs_cilium_primary_mask: bool,
) -> ExportInlineActionState:
    """Return state for the inline cilium-mask creation action."""

    if can_create_mask and needs_cilium_primary_mask:
        return ExportInlineActionState(
            visible=True,
            text=CREATE_CILIUM_MASK_TEXT,
            tooltip="Then draw cilia on the canvas.",
        )
    return ExportInlineActionState(
        visible=False,
        text=CREATE_CILIUM_MASK_TEXT,
        tooltip="",
    )
