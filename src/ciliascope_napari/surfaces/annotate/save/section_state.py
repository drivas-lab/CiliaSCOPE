"""Save-section presentation state for export blockers."""

from __future__ import annotations
import re

from collections.abc import Callable

from qtpy.QtWidgets import QLabel

from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.surfaces.annotate.save.export_presentation import CANT_FINALIZE
from ciliascope_napari.surfaces.annotate.save.blocker_disclosure import (
    SaveBlockerDisclosure,
)
from ciliascope_napari.shared.ports.save_blockers import (
    format_blocker_report_details as _render_blocker_report_details,
)
from ciliascope_napari.shared.ports.save_blockers import ExportBlockerReport

# A blocker line longer than this would wrap on a narrow dock and is
# itself the kind of essay Save for training is supposed to avoid.
_BLOCKER_LINE_MAX_CHARS = 64


def format_blocker_report_details(report: ExportBlockerReport) -> str:
    return _render_blocker_report_details(report)


# Blocker messages end with the place that fixes them, in parentheses:
# "(Load images tab)", "(Masks tab)", "(Masks › Parent links)".
_TAB_HINT_SUFFIX = re.compile(
    r" \((?:(?:Load images|Masks|Find objects|Measure|Settings) tab|Masks › [^()]*)\)$"
)


def _strip_tab_resolution_hint(message: str) -> str:
    """Remove tab-location hints from the one-line Save blocker summary."""

    text = _TAB_HINT_SUFFIX.sub("", message.strip())
    for step in (
        "Masks › Parent links",
        "Masks › Basal bodies",
        "Save for training",
        "Find objects",
        "Load images",
        "Masks",
    ):
        text = text.removesuffix(f" in {step}")
    return text.strip()


def _one_stop(text: str) -> str:
    """``text`` ending in exactly one full stop."""

    return f"{text.rstrip().rstrip('.')}."


def full_blocker_report_text(report: ExportBlockerReport) -> str:
    """Every blocker of the report in full, for a tooltip.

    The footer line holds the first blocker cut to one short line; this is
    where each reason is read whole.
    """

    messages = [entry.message for entry in report.blockers if entry.message]
    if not messages:
        return ""
    if len(messages) == 1:
        return f"{CANT_FINALIZE}: {_one_stop(messages[0])}"
    return f"{CANT_FINALIZE}:\n" + some_names(messages, shown=TOOLTIP_NAMES_SHOWN, separator="\n")


def summarize_blocker_report(report: ExportBlockerReport) -> str:
    """Render the report as the footer's one-line blocker entry."""

    if not report.blockers:
        return ""
    primary = _strip_tab_resolution_hint(report.blockers[0].message)
    if not primary:
        # Defensive: callers should never produce blank primary text,
        # but a blank slot must not render as just "Can't finalize: ...".
        return f"{CANT_FINALIZE}: {len(report.blockers)} item(s)"
    prefix = f"{CANT_FINALIZE}: "
    # Shown whole, the line is one sentence and ends in one full stop; cut
    # short, it ends in the ellipsis that says so.
    line = f"{prefix}{_one_stop(primary)}"
    if len(line) <= _BLOCKER_LINE_MAX_CHARS:
        return line
    budget = _BLOCKER_LINE_MAX_CHARS - len(prefix) - 1
    return f"{prefix}{_cut_at_a_word(primary, max(budget, 1))}…"


def _cut_at_a_word(text: str, budget: int) -> str:
    """``text`` cut to at most ``budget`` characters, at the last space that
    fits so no word is cut in two, without a trailing comma or colon. A first
    word longer than the budget is cut where the budget ends."""

    if len(text) <= budget:
        return text.rstrip()
    head = text[: budget + 1]
    space = head.rfind(" ")
    head = head[:space] if space > 0 else text[:budget]
    return head.rstrip().rstrip(",;:")


class SaveBlockerPresentationController:
    """Own Save-tab blocker summary and details presentation."""

    def __init__(
        self,
        *,
        completeness_label: QLabel,
        disclosure: SaveBlockerDisclosure,
        set_export_blocker_status: Callable[..., None],
    ) -> None:
        self._completeness_label = completeness_label
        self._disclosure = disclosure
        self._set_export_blocker_status = set_export_blocker_status

    def set_report(self, report: ExportBlockerReport) -> None:
        # In the section the blocker rows are the whole display: each names
        # its problem with a count and a button to where it is fixed, so the
        # line above them stays hidden. Its tooltip keeps every reason, which
        # the disabled Finalize button's tooltip is built from.
        summary = summarize_blocker_report(report)
        self._completeness_label.setText("")
        self._completeness_label.setVisible(False)
        self._completeness_label.setToolTip(
            some_names(
                (entry.message for entry in report.blockers),
                shown=TOOLTIP_NAMES_SHOWN,
                separator="\n",
            )
        )
        # The footer shows the short line and carries every reason in full
        # in its tooltip.
        self._set_export_blocker_status(summary, full_blocker_report_text(report))
        self.refresh_details_panel(report)

    def refresh_details_panel(self, report: ExportBlockerReport) -> None:
        """Populate the disclosure with every blocker."""

        self._disclosure.set_report(report)
