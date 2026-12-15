"""Status-footer routing for the per-sample dock shell."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QWidget

from ciliascope_napari.shared.status.footer import (
    StatusAggregator,
    save_scoped_export_blocker_message,
    status_source_has_click_affordance,
)
from ciliascope_napari.shared.status.footer_popover import (
    RecentErrorsLog,
    StatusFooterPopover,
)

# How long the outcome of a run over the folder stays in the footer. The
# header's run line and the run panel keep saying it afterwards.
FOLDER_RUN_OUTCOME_MS = 8000
# How long a failed run over the folder stays in the footer when nothing the
# person does replaces it sooner. It stays in the run panel, in the header's
# run line and in the recent errors.
FOLDER_RUN_FAILURE_MS = 30000


class StatusFooterRoutingController:
    """Route dock status events through the shared footer primitives."""

    def __init__(
        self,
        *,
        aggregator: StatusAggregator,
        status_label: Any,
        recent_errors_log: RecentErrorsLog,
        save_tab_is_active: Callable[[], bool],
        refresh_workflow_summary: Callable[[], None],
        popover_parent: QWidget | None = None,
        export_section_getter: Callable[[], Any] | None = None,
    ) -> None:
        self._aggregator = aggregator
        self._status_label = status_label
        self._recent_errors_log = recent_errors_log
        self._save_tab_is_active = save_tab_is_active
        self._refresh_workflow_summary = refresh_workflow_summary
        self._popover_parent = popover_parent
        self._export_section_getter = export_section_getter
        self._export_blocker_footer_message: str | None = None
        self._export_blocker_full_text: str | None = None
        # A folder run's failure line, which gives way to the next thing the
        # person does or to the timer, whichever comes first.
        self._passing_failure: str | None = None
        self._passing_failure_timer = QTimer(aggregator)
        self._passing_failure_timer.setSingleShot(True)
        self._passing_failure_timer.timeout.connect(self._drop_passing_failure)

    def set_status_source(
        self, source: str, message: str | None, full_text: str | None = None
    ) -> None:
        """Set the footer message of ``source``; ``full_text`` is its unshortened form."""

        if source == "export_blocker":
            text = (message or "").strip()
            self._export_blocker_footer_message = text or None
            self._export_blocker_full_text = (full_text or "").strip() or None
            self.sync_export_blocker_footer_source()
            return
        self._aggregator.set_source(source, message, full_text)
        if source == "runtime_error" and message:
            self._recent_errors_log.record(source, message)
        self.refresh_status_footer_affordance()

    def clear_status_source(self, source: str) -> None:
        if source == "export_blocker":
            self._export_blocker_footer_message = None
            self._export_blocker_full_text = None
        self._aggregator.clear_source(source)
        self.refresh_status_footer_affordance()

    def sync_export_blocker_footer_source(self) -> None:
        message = save_scoped_export_blocker_message(
            self._export_blocker_footer_message,
            self._save_tab_is_active(),
        )
        self._aggregator.set_source(
            "export_blocker", message, self._export_blocker_full_text
        )
        self.refresh_status_footer_affordance()

    def set_transient_status(
        self,
        message: str,
        clear_after_ms: int | None = None,
        full_text: str | None = None,
    ) -> None:
        """Show a passing line; left without ``clear_after_ms`` it stays as long as it takes to read."""

        self._drop_passing_failure()
        self._aggregator.set_transient(
            message,
            clear_after_ms=clear_after_ms,
            full_text=full_text,
        )
        self.refresh_status_footer_affordance()

    def confirm_transient_status(
        self, message: str, *, after_action: str, full_text: str | None = None
    ) -> None:
        """Confirm what followed an action, keeping the action's line in view."""

        self._drop_passing_failure()
        self._aggregator.confirm_transient(
            message, after_action=after_action, full_text=full_text
        )
        self.refresh_status_footer_affordance()

    def withdraw_transient_confirmation(self, full_text: str) -> None:
        """Take down a confirmation whose whole text is ``full_text``, if it still shows."""

        self._aggregator.withdraw_confirmation(full_text)
        self.refresh_status_footer_affordance()

    def show_folder_run_outcome(self, message: str | None) -> None:
        """Say how a run over the folder ended, for a while, as a passing line.

        A finished run is not a standing state of the dock: kept in the
        footer it outranked every later confirmation and refusal, a refused
        save included, for the rest of the session.
        """

        text = (message or "").strip()
        if not text:
            return
        self._drop_passing_failure()
        self._aggregator.set_transient(
            text, clear_after_ms=FOLDER_RUN_OUTCOME_MS, action=True
        )
        self.refresh_status_footer_affordance()

    def show_folder_run_failure(self, message: str | None) -> None:
        """Say a run over the folder failed, until the next thing the person does.

        The line is a warning, opens the full text on a click and enters the
        recent errors. It gives way to the next passing line (what the
        person did next, a refused save among them) or after
        :data:`FOLDER_RUN_FAILURE_MS`, whichever comes first.
        """

        text = (message or "").strip()
        if not text:
            self.clear_status_source("runtime_error")
            return
        self.set_status_source("runtime_error", text)
        self._passing_failure = text
        self._passing_failure_timer.start(FOLDER_RUN_FAILURE_MS)

    def _drop_passing_failure(self) -> None:
        failure = self._passing_failure
        self._passing_failure = None
        self._passing_failure_timer.stop()
        if failure is not None and self._aggregator.message_for("runtime_error") == failure:
            self.clear_status_source("runtime_error")

    def refresh_status_footer_affordance(self) -> None:
        active = self._aggregator.active_source()
        try:
            self._status_label.set_clickable(status_source_has_click_affordance(active))
        except RuntimeError:
            # The label is already torn down; a late status write from a
            # finishing worker has nothing left to arm.
            return

    def on_status_footer_clicked(self) -> None:
        active = self._aggregator.active_source()
        if active is None:
            return
        # A warning opens in full, and so does any line drawn shortened.
        if not (
            status_source_has_click_affordance(active) or self._footer_line_is_shortened()
        ):
            return
        # The popover has room for the whole reason; the footer line may be
        # a shortened form of it.
        message = self._aggregator.active_full_text()
        if not message:
            return
        popover = StatusFooterPopover(
            message=message,
            recent_errors=self._recent_errors_log,
            is_runtime_error=(active == "runtime_error"),
            parent=self._popover_parent,
        )
        global_origin = self._status_label.mapToGlobal(
            self._status_label.rect().topLeft()
        )
        popover.adjustSize()
        popover.move(
            global_origin.x(),
            global_origin.y() - popover.sizeHint().height() - 4,
        )
        popover.show()
        popover.raise_()

    def _footer_line_is_shortened(self) -> bool:
        is_elided = getattr(self._status_label, "is_elided", None)
        try:
            return bool(is_elided()) if is_elided is not None else False
        except RuntimeError:
            return False

    def export_blocker_popover_text(self) -> str:
        from ciliascope_napari.shared.ports.save_blockers import format_active_blockers_only

        if self._export_section_getter is None:
            return ""
        section = self._export_section_getter()
        if section is None:
            return ""
        report = getattr(section, "_cached_blocker_report", None)
        if report is None or not report.blockers:
            return ""
        return format_active_blockers_only(report)

    def on_runtime_error_message(self, message: str) -> None:
        self.set_status_source("runtime_error", message)
        self._refresh_workflow_summary()

    def on_status_event(self, source: str, message: str) -> None:
        """Route a status message whose emitter has named its own source.

        An empty message clears the source. ``transient_action`` takes the
        auto-clearing transient path. Each operation owns its progress
        line's lifecycle: the emitter clears ``inference_progress`` when
        the operation ends, and only the *first* progress line of a fresh
        operation supersedes what an earlier operation left: a stale
        failure or unmet-precondition refusal from the previous attempt,
        and a finished event such as a registered folder or an installed
        model, which outranks progress and would otherwise stand over the
        whole of the new operation. A repeating progress tick (a training
        heartbeat) finds its source already set and leaves
        those sources alone, so a failure surfaced mid-operation, or a
        folder registered while a model trains, stays in the footer.
        """

        if source == "runtime_error":
            if message:
                self.on_runtime_error_message(message)
            else:
                self.clear_status_source("runtime_error")
            self._refresh_workflow_summary()
            return
        if source == "transient_action":
            if message:
                # A section's transient line reports what one of its actions
                # did, so a save that follows keeps it in view.
                self._drop_passing_failure()
                self._aggregator.set_transient(message, action=True)
                self.refresh_status_footer_affordance()
            self._refresh_workflow_summary()
            return
        if (
            source == "inference_progress"
            and message
            and self._aggregator.message_for("inference_progress") is None
        ):
            self.clear_status_source("runtime_error")
            self.clear_status_source("precondition_blocker")
            self.clear_status_source("training_event")
        self.set_status_source(source, message or None)
        self._refresh_workflow_summary()


class RoutedStatusSources:
    """``set_source``/``clear_source`` pair a run over the folder reports through.

    It goes through the routing controller: a caller that wrote to the
    aggregator directly would set the message but leave the footer's click
    affordance and the recent-errors list untouched, so a failed folder-wide
    run would read as a warning that nothing happens on clicking.

    What the run says is shown where it is read. Its progress is in the
    header's run line on every tab, so the footer does not say it again.
    How it ended (``training_event``) is a passing line, and a failure
    (``runtime_error``) stays only until the next thing the person does;
    neither stands over later confirmations and refusals for the rest of
    the session.
    """

    def __init__(self, controller: StatusFooterRoutingController) -> None:
        self._controller = controller

    def set_source(self, source: str, message: str | None) -> None:
        if source == "inference_progress":
            return
        if source == "training_event":
            self._controller.show_folder_run_outcome(message)
            return
        if source == "runtime_error":
            self._controller.show_folder_run_failure(message)
            return
        self._controller.set_status_source(source, message)

    def clear_source(self, source: str) -> None:
        if source in ("inference_progress", "training_event"):
            return
        self._controller.clear_status_source(source)
