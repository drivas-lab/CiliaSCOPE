"""Settings → Updates control: check for and install a newer release.

A thin shell over :mod:`ciliascope.distribution`. The "Check for updates" button
runs the non-raising probe on a worker thread and reports the result or an
actionable reason; the "Update" button (enabled only once a check confirms a
newer release) runs the core ``fetch_and_stage_update`` orchestration on a
worker thread, then asks the user to restart so the staged install is applied
on the next launch. No work runs on the UI thread and the env is never mutated
while running.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QThread
from qtpy.QtWidgets import QLabel, QPushButton

import ciliascope
from ciliascope.distribution.update.probe import probe_status_or_reason
from ciliascope.distribution.update.release_check import UpdateStatus
from ciliascope.distribution.update.updater import fetch_and_stage_update
from ciliascope_napari.shared.chrome import SectionGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.shared.workers import (
    live_thread_or_none,
    run_in_background,
    stop_thread_on_close,
)

_RESTART_MESSAGE = "Restart required: close and reopen CiliaSCOPE to finish updating."
_UPDATE_ENABLED_TOOLTIP = (
    "Download and stage the newer release; restart to finish."
)
_UPDATE_DISABLED_TOOLTIP = (
    "Check for updates to enable Update when a newer release is available."
)


class UpdatesGroup(SectionGroup):
    """Check-for-updates and one-click update control for the Settings tab."""

    def __init__(
        self,
        *,
        install_root: Path | str | None = None,
        status: Callable[[str], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__("Updates", "", parent)
        self.setObjectName("CiliaSCOPESettingsUpdatesGroup")
        self._install_root = install_root
        self._status_cb = status
        self._thread: QThread | None = None
        self._available_version: str | None = None

        layout = self.layout()
        self.version_label = QLabel(
            f"Installed version: {ciliascope.__version__}", self
        )
        self.version_label.setObjectName("CiliaSCOPESettingsUpdatesVersionLabel")
        self.version_label.setWordWrap(True)
        allow_narrow_width(self.version_label)
        layout.addWidget(self.version_label)

        self.check_button = set_button_role(
            QPushButton("Check for updates", self), "secondary"
        )
        self.check_button.setObjectName("CiliaSCOPESettingsCheckForUpdatesButton")
        self.check_button.setToolTip(
            "Ask the distribution server whether a newer release exists."
        )
        self.check_button.clicked.connect(self._on_check_clicked)
        layout.addWidget(self.check_button)

        self.update_button = set_button_role(
            QPushButton("Update", self), "primary"
        )
        self.update_button.setObjectName("CiliaSCOPESettingsUpdateButton")
        self.update_button.clicked.connect(self._on_update_clicked)
        self._set_update_button_enabled(False)
        layout.addWidget(self.update_button)

        self.update_status_label = QLabel("", self)
        self.update_status_label.setObjectName("CiliaSCOPESettingsUpdatesStatusLabel")
        self.update_status_label.setWordWrap(True)
        allow_narrow_width(self.update_status_label)
        layout.addWidget(self.update_status_label)

    # -- threading seam (overridden in tests to run synchronously) ----------

    def _run_async(
        self,
        fn: Callable[[], object],
        on_done: Callable[[object], None],
        on_failed: Callable[[str], None],
    ) -> None:
        self._thread = run_in_background(fn, on_done, on_failed)
        # The worker thread deletes itself on completion, so the reference
        # held here would dangle; drop it as soon as the thread finishes so
        # nothing dereferences a freed QThread.
        self._thread.finished.connect(self._forget_thread)

    def _forget_thread(self) -> None:
        self._thread = None

    def active_update_thread(self) -> QThread | None:
        """The running worker thread, if any (for teardown coordination).

        A reference to a thread that is no longer running, including one
        whose C++ object the worker already deleted, is dropped.
        """
        live = live_thread_or_none(self._thread)
        if live is None:
            self._thread = None
        return live

    def closeEvent(self, event) -> None:
        # If this group is closed explicitly (not via dock teardown), let an
        # in-flight worker finish so the QThread is never destroyed mid-run.
        stop_thread_on_close(self._thread)
        super().closeEvent(event)

    def _set_update_button_enabled(self, enabled: bool) -> None:
        self.update_button.setEnabled(enabled)
        self.update_button.setToolTip(
            _UPDATE_ENABLED_TOOLTIP if enabled else _UPDATE_DISABLED_TOOLTIP
        )

    def _set_status(self, message: str) -> None:
        self.update_status_label.setText(message)
        if self._status_cb is not None:
            self._status_cb(message)
        session_log.get_session_logger().info("annotator update: %s", message)

    # -- check ---------------------------------------------------------------

    def _on_check_clicked(self) -> None:
        self.check_button.setEnabled(False)
        self._set_update_button_enabled(False)
        self.update_button.setText("Update")
        self._available_version = None
        self._set_status("Checking for updates…")
        self._run_async(probe_status_or_reason, self._on_check_done,
                        self._on_check_failed)

    def _on_check_done(self, result: object) -> None:
        self.check_button.setEnabled(True)
        status, reason = result  # type: ignore[misc]
        if reason is not None:
            self._available_version = None
            self._set_update_button_enabled(False)
            self._set_status(reason)
            return
        assert isinstance(status, UpdateStatus)
        if status.available:
            self._available_version = status.latest
            self._set_update_button_enabled(True)
            self.update_button.setText(f"Update to {status.latest}")
            self._set_status(f"Version {status.latest} is available.")
        else:
            self._available_version = None
            self._set_update_button_enabled(False)
            self._set_status(f"You are on the latest version ({status.current}).")

    def _on_check_failed(self, message: str) -> None:
        # probe_status_or_reason does not raise, but guard the thread path anyway.
        self.check_button.setEnabled(True)
        self._set_update_button_enabled(False)
        self._set_status(message)

    # -- update --------------------------------------------------------------

    def _resolved_install_root(self) -> Path:
        if self._install_root is not None:
            return Path(self._install_root)
        # The launchers and ``pixi run`` start napari from the install root, but
        # a user who launches from a subdirectory would otherwise stage into the
        # wrong place, so resolve the pixi project root rather than trusting the
        # raw working directory. Imported at call time so the lookup goes
        # through the updater module each time: the test isolation fixture
        # patches the resolver there, and a module-scope import would have
        # bound the unpatched function before the fixture ran, as at the other
        # call sites.
        from ciliascope.distribution.update.updater import resolve_install_root

        return resolve_install_root()

    def _on_update_clicked(self) -> None:
        self._set_update_button_enabled(False)
        self.check_button.setEnabled(False)
        self._set_status("Downloading and installing the update, please wait…")
        root = self._resolved_install_root()
        self._run_async(lambda: fetch_and_stage_update(root),
                        self._on_update_done, self._on_update_failed)

    def _on_update_done(self, version: object) -> None:
        self.update_button.setEnabled(False)
        self.update_button.setText("Restart to finish")
        self.update_button.setToolTip(_RESTART_MESSAGE)
        self._set_status(f"Version {version} downloaded. {_RESTART_MESSAGE}")

    def _on_update_failed(self, message: str) -> None:
        self.check_button.setEnabled(True)
        # leave the Update button enabled so the user can retry the download
        self._set_update_button_enabled(self._available_version is not None)
        self._set_status(message)


__all__ = ["UpdatesGroup"]
